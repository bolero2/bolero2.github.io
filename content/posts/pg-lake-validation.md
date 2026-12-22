{"title": "pg_lake 이관 전후 데이터 비교와 목록 조회 쿼리 검증", "date": "2026-12-22", "category": "Systems", "topic": "데이터베이스", "series": "pg_lake 도입기", "order": 2}
## 0. Intro

JSON이나 CSV로 가지고 있던 데이터를 Table로 옮겼다고 하자. 제대로 옮겨졌는지 확인하려면 어떻게 해야 할까?

일단 양쪽에서 count(*)를 실행해봤다. 아래는 건수가 같아도 내용이 달라지는 간단한 예제이다.

~~~text
기존 데이터       3
이관한 데이터     3
~~~

그럼 잘 된 걸까? 아래의 경우를 보자.

## 1. EXCEPT와 EXCEPT ALL

pg_lake 이관 과정에서 확인할 내용을 간단한 예제로 바꿨다. 아래 코드는 PostgreSQL 16에서 임시 Table 두 개로 실행했다. pg_lake가 설치되어 있지 않아도 된다.

~~~sql
CREATE TEMP TABLE labels (id int, label text);
INSERT INTO labels VALUES (1,'cat'), (1,'cat'), (2,'dog');

CREATE TEMP TABLE migrated AS
SELECT * FROM labels WHERE id = 2;
INSERT INTO migrated VALUES (1,'cat'), (2,'dog');
~~~

딱 봐도 다르다. 그런데 아래와 같이 해보면 아무것도 안 나온다.

~~~sql
SELECT * FROM labels
EXCEPT
SELECT * FROM migrated;
~~~

중복을 제거하면 둘 다 (1, cat), (2, dog)이기 때문이다. 뒤에 ALL만 붙여서 양쪽을 바꿔가며 실행해보자.

~~~sql
SELECT * FROM labels EXCEPT ALL SELECT * FROM migrated;
SELECT * FROM migrated EXCEPT ALL SELECT * FROM labels;
~~~

~~~text
1 | cat
2 | dog
~~~

cat 한 개가 빠지고 dog 한 개가 더 들어갔다. 실제로는 파일 하나에 같은 Class의 물체가 여러 개 있을 수 있다. 이 경우 위치까지 비교하려면 Bounding Box 좌표나 Annotation ID도 SELECT에 포함시켜야 한다. 이관 도중에도 Label이 수정된다면 비교할 시점부터 맞춰놓자.

## 2. 목록 API

목록을 10개씩 가져오도록 구현해보자. 뒷 페이지가 느려서 저장 방식을 바꾼다고 했을 때, 우선 아래 두 쿼리를 구분해서 측정해보고 싶었다.

~~~sql
CREATE TEMP TABLE files AS
SELECT i AS id, i/10 AS created
FROM generate_series(1,100000) i;
CREATE INDEX ON files (created,id);
ANALYZE files;

EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF)
SELECT * FROM files ORDER BY created,id
OFFSET 90000 LIMIT 10;

EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF)
SELECT * FROM files WHERE (created,id) > (9000,90000)
ORDER BY created,id LIMIT 10;
~~~

실행 결과에서 Index Only Scan 부분만 가져왔다.

~~~text
OFFSET     actual rows=90010 loops=1
WHERE      actual rows=10    loops=1
~~~

둘 다 화면에는 10개가 뜬다. 첫 번째는 앞에서 90,000개를 읽고 버렸다. 두 번째는 직전 페이지의 마지막 값을 알고 있는 경우이다.

참고로 created만 가지고 비교해보면 90001번부터 90009번까지가 사라진다. SQL에서 정수끼리 나눴으니 얘네들도 created가 9000이다. 그래서 id도 같이 넘겼다.

이건 PostgreSQL의 인덱스를 사용한 결과이다. [Iceberg Table](/posts/pg-lake-iceberg/)에서도 똑같이 10개만 읽는다는 의미는 아니다. 그쪽은 파일 배치와 실제 읽은 범위까지 따로 확인해야 한다. API에서는 여기에 전체 개수 조회, 응답 변환 시간도 들어간다. 목록 쿼리 하나만 측정하고 API가 빨라졌다고 하면 곤란하다.

## 3. 실제로 파일 목록을 옮길 때

파일 목록을 관리하던 부분을 예로 들어보자. 예전에는 작업 한 건에 해당하는 파일의 ID를 JSONB의 배열에 넣어뒀다. 작업을 하나 만들면서 이미지를 선택하면 아래와 비슷한 형태가 된다. 테이블 이름과 ID는 설명하기 위해 바꿨다.

~~~text
작업   선택 개수   설정
A         3       {"files": [7, 2, 5]}
B         2       {"files": [2, 8]}
~~~

이 중 2번 이미지를 사용하는 작업을 가져오거나 A에서 아직 처리하지 않은 이미지만 가져오고 싶다. 이때 작업과 파일의 관계를 따로 관리하면 다른 테이블의 데이터와 같이 조회할 수 있다.

~~~text
작업   파일
A       7
A       2
A       5
B       2
B       8
~~~

여기서 2번은 두 번 나온다. 파일 ID 하나로 중복을 제거하면 안 되고 작업과 파일을 묶어서 비교해야 한다.

### 3.1. 한 번 이관하다가 중단했다면?

JSON에는 7, 2, 5가 있는데 이관할 테이블에 2, 5가 이미 들어 있다. 그럼 7만 넣어주면 되지 않을까?

일단 왜 두 개만 있는지 모른다. 이관 도중에 중단된 건지, 다른 쪽에서 7을 제외한 건지, 잘못된 작업의 데이터를 옮긴 건지 구분할 수 없다. 이때 무조건 두 목록을 합치면 제외한 이미지를 다시 집어넣을 수도 있다.

실제로 이관 프로그램을 작성할 때는 다음과 같이 나눴다.

| 기존 배열 | 대상에 있는 ID | 처리 |
|---|---|---|
| 7, 2, 5 | 없음 | 입력 후 다시 읽어서 대조 |
| 7, 2, 5 | 2, 5, 7 | 추가 입력 없이 전환 가능 |
| 7, 2, 5 | 2, 5 | 전환 보류 |
| 7, 2, 5 | 2, 5, 8 | 전환 보류 |
| 7, 2, 2 | 없음 | 원본부터 확인 |

원본은 ID의 형식, 배열의 길이와 작업에 저장한 개수가 같은지, 중복된 ID는 없는지 확인했다. 순서가 다른 건 상관없어서 양쪽을 정렬해서 비교했다. 여기서 set으로 바꿔서 비교해 버리면 앞에서 봤던 중복 문제가 다시 생긴다.

### 3.2. 언제부터 새로운 Table을 조회할까?

~~~mermaid
flowchart TD
    accTitle: 작업 한 건의 기존 파일 배열을 별도 테이블로 이관하는 과정
    A[작업 행 잠금 후 다시 조회] --> B{이미 전환했는가}
    B -->|예| C[개수와 중복 및 전환 표시 확인]
    B -->|아니오| D[기존 배열 검증]
    D --> E{대상 목록 상태}
    E -->|비어 있음| F[입력 후 다시 조회]
    E -->|기존 행 있음| G{원본과 전체 ID 일치}
    F --> G
    G -->|아니오| H[해당 작업 보류]
    G -->|예| I[배열 제거 및 조회 위치 변경]
    I --> J[Commit]
~~~

처음에는 실제 데이터를 변경하지 않고 이관할 수 있는 상태인지만 확인한다. 이 결과를 그대로 믿고 나중에 INSERT를 실행해도 될까? 확인한 다음에 사용자가 이미지를 한 장 더 추가할 수 있다.

그래서 적용할 때는 작업을 수정하는 쪽과 동일한 작업 행에 잠금을 잡고 원본을 다시 읽는다. JSON 배열을 행으로 풀어서 입력한 다음에는 실제로 저장된 ID들을 다시 가져온다. 여기까지 일치한 후에야 기존 배열을 제거하고 새 테이블을 읽도록 표시한다. 이 과정을 [하나의 Transaction](/posts/iceberg-transaction/)에서 처리했다.

이미 전환한 작업은 기존 배열을 지웠으니 원래 ID와 전부 비교할 수 없다. 재실행할 때는 전환 표시와 기존 배열이 동시에 남아 있는지, 전체 행 수와 서로 다른 ID의 개수가 예상과 맞는지를 확인한다. 같은 개수로 다른 파일을 바꿔치기한 것까지 찾는 검사는 아니다. **원본과 전체 ID를 대조할 수 있는 마지막 시점은 배열을 지우기 전**이다.

이관 단위도 전체가 아니라 작업 한 건씩으로 잡았다. 기존 자료에 이상이 있는 경우 해당 작업을 보류하고 나머지를 확인한다. 보류한 게 하나라도 있다면 프로그램 종료 시에 알 수 있도록 했다. 이관 프로그램이 마지막 작업까지 도달했다는 것과 전체 이관이 끝났다는 건 다르다.

참고 자료 · [PostgreSQL의 집합 연산](https://www.postgresql.org/docs/current/queries-union.html)


## 4. 개수가 같은데도 이관이 덜 된 경우

위 예제에서 작업 A의 5번을 빼고 2번을 한 번 더 넣어보자. 아래 SQL은 PGlite에서 임시 테이블로 실행했다. 각 출력은 SELECT 결과를 순서대로 표시했다.
~~~sql
CREATE TEMP TABLE tasks (id text, config jsonb);
INSERT INTO tasks VALUES ('A','{"files":[7,2,5]}'), ('B','{"files":[2,8]}');
CREATE TEMP VIEW original AS
SELECT id, item::int AS file_id
FROM tasks CROSS JOIN LATERAL
jsonb_array_elements_text(config->'files') AS f(item);

CREATE TEMP TABLE migrated (id text, file_id int);
INSERT INTO migrated VALUES ('A',7),('A',2),('A',2),('B',2),('B',8);
SELECT (SELECT count(*) FROM original) AS old_count,
       (SELECT count(*) FROM migrated) AS new_count;

CREATE TEMP VIEW diff AS
SELECT 'missing' AS kind, * FROM
  (TABLE original EXCEPT ALL TABLE migrated) x
UNION ALL
SELECT 'extra', * FROM
  (TABLE migrated EXCEPT ALL TABLE original) y;
SELECT * FROM diff ORDER BY kind;
SELECT count(*) FROM (TABLE migrated EXCEPT TABLE original) x;
~~~

~~~text
5 | 5
extra | A | 2
missing | A | 5
0
~~~

마지막 결과를 보면 이관한 쪽에만 존재하는 값이 0개이다. A의 2번 파일은 원래도 있었기 때문이다. ALL을 붙여야 원래 한 개 있던 것을 빼고 추가로 들어간 한 개가 남는다.

이 상태에서 누락된 5번만 다시 넣으면 어떻게 될까? missing은 사라져도 extra는 남는다. 중간에 종료한 작업을 이어서 할 때 원본을 남겨둔 채 양쪽을 모두 비교한 이유이다. 이 예제는 소속과 중복 횟수만 비교한다. 배열의 순서까지 유지해야 한다면 WITH ORDINALITY로 위치를 함께 가져와야 한다.
