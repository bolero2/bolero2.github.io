{"title": "데이터셋 복제와 스냅샷 생성 시 동시성 제어", "date": "2026-12-22", "category": "Dev", "topic": "백엔드"}
## 0. Intro

어제 학습시킨 모델에서 Parameter 하나만 변경해 다시 학습시켜 보고 싶었다. 어제 사용한 Dataset의 이름은 알고 있다. 그런데 어제의 이미지와 Label까지 그대로 가져올 수 있을까?

예를 들어 어제 잘못 라벨링한 이미지를 오늘 아침에 수정했다면 이름은 그대로인데 정답은 바뀌어 있다.

## 1. Dataset 복제

우선 이미지와 Label을 어떻게 복제했는지부터 살펴보자.

~~~sql
CREATE TEMP TABLE dataset_labels (id int PRIMARY KEY, label text);
INSERT INTO dataset_labels VALUES (1, 'cat');
CREATE TEMP TABLE copied AS SELECT id FROM dataset_labels;
UPDATE dataset_labels SET label = 'dog' WHERE id = 1;
SELECT * FROM copied JOIN dataset_labels USING (id);
~~~

~~~text
 id | label
  1 | dog
~~~

분명히 cat일 때 복제했는데 dog가 나왔다. 사실 복사한 건 id밖에 없으니 당연한 결과이다. 원본과 같은 이미지를 사용하되 현재 Label을 계속 따라가야 한다면 이렇게 사용하는 게 맞다.

학습한 시점의 데이터를 다시 불러오려면? Label 자체를 복사하거나, 당시의 Label을 조회할 수 있는 변경 불가능한 Revision을 같이 저장해야 한다. 이미지가 같은 경로에 덮어써질 수 있다면 이미지도 마찬가지이다.

## 2. 동시에 두 번 실행되는 경우

한 Dataset의 같은 Revision을 두 번 확정하는 경우도 생각해보자. SELECT로 먼저 있는지 확인하고 없으면 INSERT하도록 해보자.

~~~mermaid
sequenceDiagram
    accTitle: 두 요청이 모두 중복 확인을 마친 뒤 같은 리비전을 저장하는 경우
    participant A as 요청 A
    participant DB as PostgreSQL
    participant B as 요청 B
    A->>DB: SELECT
    DB-->>A: 없음
    B->>DB: SELECT
    DB-->>B: 없음
    A->>DB: INSERT 후 COMMIT
    B->>DB: 같은 키로 INSERT
    DB-->>B: UNIQUE 제약 시 충돌
~~~

A가 INSERT하기 전에 B까지 SELECT를 해버렸다. 둘 다 없는 게 맞다.

PostgreSQL에서 아래와 같이 만들어보자. psql 기본 설정에서 앞의 TEMP TABLE을 만든 세션에 아래 내용을 붙여넣으면 된다. 스크립트 파일로 실행하는 경우에는 psql -f를 사용하자. 여러 문장을 하나의 -c 인자로 넘기면 ROLLBACK할 때 앞에서 생성한 Table까지 없어질 수 있다.

~~~sql
CREATE TEMP TABLE snapshots (
    dataset_id int, revision int, file_id int, label text,
    PRIMARY KEY (dataset_id, revision, file_id)
);

BEGIN;
INSERT INTO snapshots
SELECT 10, 1, id, label FROM dataset_labels;
UPDATE dataset_labels SET label = 'bird' WHERE id = 1;
SELECT label FROM snapshots WHERE dataset_id = 10;
ROLLBACK;

SELECT count(*) FROM snapshots;
~~~

첫 번째 SELECT의 결과는 dog, 마지막 결과는 0이다. 중간에 실패한 경우를 보기 위해 ROLLBACK을 해봤다. 위 코드는 하나의 세션에서 실행하는 예제라서 두 사람이 동시에 실행하는 상황을 검증할 수는 없다.

## 3. 복제 도중에 수정하면?

여기서 한 가지 더 생각해 볼 게 있다. 파일이 많아서 100개씩 나눠서 조회했다고 하자. 1~100번을 읽은 다음에 누군가 101번의 Label을 수정했다.

PostgreSQL의 기본 Read Committed에서는 Transaction 안에서도 다음 SELECT에서 다른 Transaction이 Commit한 결과를 읽을 수 있다. 따라서 같은 시점을 읽어야 한다면 한 문장으로 복사하거나, 여러 번 조회할 경우 Repeatable Read에서 같은 Snapshot을 읽도록 할 수 있다.

반면 동일 Revision의 중복 생성을 막으려면 확정 이력 자체에 (dataset_id, revision) Unique 제약 조건을 두고 그 이력과 하위 데이터를 같이 Commit하는 편이 좋다. 위 예제의 PK만으로는 파일이 한 장도 없는 Dataset을 두 번 확정한 경우를 찾아낼 수 없다.

참고 자료 · [PostgreSQL Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html)
