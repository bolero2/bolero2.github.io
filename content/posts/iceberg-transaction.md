{"title": "PostgreSQL과 Iceberg 테이블 변경을 하나의 트랜잭션으로 처리하기", "date": "2026-12-22", "category": "Systems", "topic": "데이터베이스", "series": "pg_lake 도입기", "order": 4}
폴더에 이미지가 10장 있다. 한 장을 더 올렸는데, 폴더 옆에는 여전히 10이라고 적혀 있다. 폴더를 클릭해 보면 11장이 나온다.

이럴 때는 화면에서 새로고침부터 해볼 것 같다. 그런데 API를 각각 호출해도 한쪽은 10, 다른 쪽은 11이라면?

## 파일을 등록할 때

[pg_lake](/posts/pg-lake-iceberg/)를 사용하면서 파일은 Iceberg Table에, 폴더의 정보는 일반 PostgreSQL Table에 관리하는 부분이 있었다. 설명을 위해 컬럼을 줄이면 아래와 같다.

~~~text
files          id, folder_id, name
folders        id, file_count
~~~

파일을 등록할 때 files에 한 줄을 추가하고 folders의 file_count도 증가시켜야 한다. 처음에는 두 테이블이 서로 다른 DB에 있었다. 첫 번째 DB에 Commit한 다음 두 번째 DB에서 오류가 발생하면 두 번째 DB에서 Rollback을 해도 이미 등록한 파일은 그대로 남는다.

그러면 순서를 바꿔보면 어떨까? 이번엔 파일은 없는데 개수만 늘어날 수 있다.

## 한쪽에서 오류가 발생하면?

두 테이블을 같은 DB의 한 연결에서 사용할 수 있게 구성하고 하나의 Transaction으로 처리하도록 변경했다. 이때 확인하고 싶었던 것은 정상적으로 등록되는 경우보다 중간에 오류가 났을 때였다.

아래 예제는 PostgreSQL에서 간단하게 확인해 볼 수 있도록 두 테이블 모두 임시 테이블로 만들었다.

~~~sql
BEGIN;
CREATE TEMP TABLE folders (id int PRIMARY KEY, file_count int);
CREATE TEMP TABLE files (id int PRIMARY KEY, folder_id int, name text);
INSERT INTO folders VALUES (1, 0);
COMMIT;

BEGIN;
INSERT INTO files VALUES (1, 1, 'a.png');
UPDATE folders SET file_count = file_count + 1 WHERE id = 1;
SELECT file_count, (SELECT count(*) FROM files) FROM folders;
ROLLBACK;
SELECT file_count, (SELECT count(*) FROM files) FROM folders;
~~~

Transaction 안에서는 1, 1이고 Rollback한 뒤에는 0, 0이다. 새 연결에서 같은 예제의 ROLLBACK을 COMMIT으로 바꾸면 마지막에도 1, 1이 나온다.

여기서 한 가지 더 확인해 볼 게 있다. UPDATE의 조건을 id = 2로 바꿔보자. 폴더가 없어서 수정한 행은 0개이다. SQL 실행 자체는 성공한다. 이 상태에서 Commit을 하면 파일은 추가되는데 폴더의 개수는 그대로다. 그래서 수정한 행의 개수까지 확인해야 한다.

위 예제로 확인할 수 있는 건 Transaction의 범위까지이다. 실제 pg_lake 환경에서는 files 쪽을 Iceberg Table로 두고 별도 연결에서 Commit 전후에 어떤 행이 보이는지도 확인해야 한다. 또 이미 Storage에 올려 놓은 이미지 자체가 DB의 Rollback으로 지워지지는 않는다. 이 부분은 [업로드 후처리](/posts/upload-timeout/)와 연결된다.


## 수정한 행이 0개일 때 Rollback하기

그럼 UPDATE가 아무것도 수정하지 않았을 때 어떻게 처리하면 될까? 앞의 예제와 별도로 새 연결에서 실행해보자. 아래 SQL은 PGlite에서 임시 테이블로 실행했다. 각 출력은 SELECT 결과를 순서대로 표시했다.
~~~sql
CREATE TEMP TABLE folders (id int PRIMARY KEY, file_count int);
CREATE TEMP TABLE files (id int PRIMARY KEY, folder_id int);
INSERT INTO folders VALUES (1,0);
DO $$
BEGIN
  INSERT INTO files VALUES (7,2);
  UPDATE folders SET file_count=file_count+1 WHERE id=2;
  IF NOT FOUND THEN
    RAISE no_data_found;
  END IF;
EXCEPTION WHEN no_data_found THEN
  NULL;
END $$;
SELECT count(*) AS files_after_error FROM files;
INSERT INTO files VALUES (7,1);
UPDATE folders SET file_count=file_count+1 WHERE id=1;
SELECT file_count,(SELECT count(*) FROM files) AS actual FROM folders;
~~~

~~~text
0
1 | 1
~~~

처음에 추가한 7번이 그대로 남아 있다면 두 번째 INSERT에서 PK 중복으로 실패했을 것이다. 여기서는 UPDATE 직후 FOUND를 확인해서 예외를 발생시켰고, 예외가 발생한 블록에서 수행한 INSERT도 취소됐다.

뒤에 있는 SELECT를 실행하려고 예제에서만 해당 예외를 잡아서 넘겼다. 실제 API에서는 호출한 쪽에서도 등록에 실패한 사실을 알 수 있어야 한다. 그리고 마지막 두 문장은 재등록 결과를 보기 위한 것으로, 서비스에서는 두 작업을 같은 Transaction에 넣어야 한다. 이 실험에서는 PostgreSQL의 예외 처리만 확인했다.
