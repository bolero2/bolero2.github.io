{"title": "PostgreSQL pg_lake와 Apache Iceberg의 저장 구조", "date": "2026-12-22", "category": "Systems", "topic": "데이터베이스", "series": "pg_lake 도입기", "order": 1}
## 0. Intro

파일 목록을 PostgreSQL에서 조회하려고 pg_lake를 공부하다가 헷갈렸던 게 한 가지 있다.

PostgreSQL에서 Table을 만들었다. 실제 데이터는 S3에 Parquet 파일로 저장된다고 한다. 그럼, S3에 있는 Parquet 파일을 전부 읽어오면 Table을 조회한 것과 결과가 같을까?

예를 들어 이미지에 Label을 붙여서 아래와 같이 저장했다고 하자.

~~~text
image_id    label
       1    cat
       2    dog
~~~

첫 번째 이미지의 Label을 잘못 입력했다. cat을 dog로 수정해보자.

## 1. CREATE TABLE

~~~sql
CREATE TABLE labels (
    image_id bigint,
    label text
) USING iceberg;

INSERT INTO labels VALUES (1, 'cat'), (2, 'dog');
UPDATE labels SET label = 'dog' WHERE image_id = 1;
SELECT * FROM labels ORDER BY image_id;
~~~

pg_lake와 저장 경로가 설정된 환경에서 사용하는 예제이다. 평소 PostgreSQL에서 Table을 만들 때와 차이는 맨 뒤에 붙은 USING iceberg이다. 기본 저장 방식인 heap을 사용한다면 PostgreSQL이 관리하는 Page에 Tuple이 저장된다.

위의 SELECT 결과는 dog, dog가 나올 것이다. 그럼 아까 저장했던 cat은 어디로 갔을까?

## 2. Parquet 파일을 열어보면

조금 단순하게 생각해서, 수정할 때 파일 전체를 다시 쓰는 경우를 예로 들어보겠다.

~~~text
a.parquet    (1, cat)  (2, dog)
b.parquet    (1, dog)  (2, dog)
~~~

a.parquet을 읽고 있는 도중에 다른 사람이 UPDATE를 했다면? 기존 파일을 읽던 쪽에서는 a.parquet을 마저 읽으면 된다. 수정 후 새로 조회하는 쪽에서는 b.parquet을 읽으면 된다.

문제는, 이 Directory에 들어가서 *.parquet으로 읽게 되면 4개가 나와버린다는 것이다. 파일의 최종 수정 시간을 가지고 판단할 수도 없다. 가령 3번째 이미지를 단순히 추가한 경우에는 기존 파일도 같이 읽어야 하기 때문이다.

## 3. Apache Iceberg

Iceberg v2를 기준으로 보면 아래와 같이 찾아갈 수 있다.

~~~mermaid
flowchart TD
    accTitle: Iceberg v2에서 현재 스냅샷이 참조하는 데이터 파일을 찾는 순서
    A[Table metadata] --> B[현재 Snapshot]
    B --> C[Manifest List]
    C --> D[Manifest]
    D --> E[b.parquet]
    A -.-> F[이전 Snapshot]
    F -.-> G[이전 Manifest List]
    G -.-> H[이전 Manifest]
    H -.-> I[a.parquet]
    style E fill:#d6f4ec,stroke:#08795c,color:#12372e
~~~

여기서 Parquet은 한 파일 안에 어떤 Column이 어떤 형태로 저장되어 있는지에 관련된 파일 포맷이고, Iceberg는 여러 파일을 묶어서 하나의 Table로 관리하는 포맷이다. pg_lake는 PostgreSQL에서 이 Table을 SQL로 다룰 수 있도록 해준다.

위의 예에서 수정 전 Snapshot에서는 a.parquet, 수정 후 Snapshot에서는 b.parquet을 찾아가게 된다. 여기서 또 한 가지, 매번 수정할 때마다 무조건 Parquet 파일을 통째로 새로 만드는 것도 아니다. 원래 Data File을 두고 어떤 Row를 제외할지 Delete File에 기록하는 방식도 있다. 이 경우에는 Data File의 내용만 봐서는 더더욱 알 수가 없다.


## 4. Parquet 파일을 전부 읽어보자

파일이 몇 개 남아 있는지 궁금해서 로컬에 Iceberg Table을 하나 만들어봤다. 여기서는 pg_lake를 설치하지 않고 Python 3.12에서 PyIceberg를 사용했다. Catalog는 메모리에, 데이터 파일은 임시 디렉토리에 저장했다.

~~~bash
python -m pip install 'pyiceberg[sql-sqlite,pyarrow]==0.12.0'
~~~

위에서 한 행의 Label을 수정한 결과를 만들어보자. 파일 교체 전후를 비교하기 위해 이번에는 두 행이 들어 있는 Table 전체를 overwrite했다.

~~~python
from pathlib import Path
from tempfile import TemporaryDirectory
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog import load_catalog

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    catalog = load_catalog("local", type="sql",
        uri="sqlite:///:memory:", warehouse=root.as_uri())
    catalog.create_namespace("demo")
    data = pa.table({"image_id": [1, 2], "label": ["cat", "dog"]})
    table = catalog.create_table("demo.labels", schema=data.schema)
    table.append(data)
    old = table.current_snapshot().snapshot_id
    table.overwrite(pa.table({"image_id": [1, 2], "label": ["dog", "dog"]}))

    for version in (old, table.current_snapshot().snapshot_id):
        scan = table.scan(snapshot_id=version)
        print(len(list(scan.plan_files())), scan.to_arrow()["label"].to_pylist())
    files = list(root.rglob("*.parquet"))
    print(len(files), sum(pq.read_metadata(p).num_rows for p in files))
~~~

~~~text
1 ['cat', 'dog']
1 ['dog', 'dog']
2 4
~~~

첫 번째 줄은 변경하기 전에 저장해둔 Snapshot ID로 조회했다. 두 번째 줄에서는 현재 Snapshot ID를 사용했다. 두 경우 모두 읽을 파일은 한 개이고 두 행을 가져왔다.

마지막 줄에서는 Catalog에 물어보지 않고 디렉토리를 열어봤다. 파일은 두 개이고 행 수를 더하면 4가 나온다. 지금 cat이라고 입력한 이미지는 한 장도 없어야 하는데, 파일을 전부 열어서 검색하면 여전히 한 장이 나온다. 그렇다고 예전 파일을 지워버리면 첫 번째 조회는 어떻게 될까?

이 예제에서 파일이 두 개가 된 건 전체를 교체해서이다. pg_lake에서 UPDATE 한 번에 생성되는 파일 수를 측정한 결과는 아니다.

처음에 궁금했던 건 “파일을 어디에 저장하지?”였는데, 막상 이관한 데이터를 확인하려고 보니 “그래서 이 중에서 어떤 파일을 읽어야 하지?”가 문제가 되었다.

[이관한 데이터 비교하기](/posts/pg-lake-validation/)에서는 일단 양쪽 Table을 SQL로 조회해서 결과를 비교해보겠다.

참고 자료 · [pg_lake](https://github.com/Snowflake-Labs/pg_lake) · [Apache Iceberg Table Spec](https://iceberg.apache.org/spec/)
