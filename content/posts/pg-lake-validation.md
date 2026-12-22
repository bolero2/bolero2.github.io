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

참고 자료 · [PostgreSQL의 집합 연산](https://www.postgresql.org/docs/current/queries-union.html)
