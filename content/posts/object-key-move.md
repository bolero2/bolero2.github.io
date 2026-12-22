{"title": "객체 스토리지 파일 이동 시 경로와 인덱스 동기화", "date": "2026-12-22", "category": "Systems", "topic": "스토리지"}
이미지가 안 나와서 Storage를 확인해봤다. 원본도 있고 Thumbnail도 있다. 파일이 있는데도 안 보인다면 지금 화면에서는 어느 경로로 요청하고 있는 걸까?

예를 들어 a/1.jpg를 b/1.jpg로 옮겼다고 하자. 파일명으로만 검색하면 이동 전이나 이동 후나 1.jpg가 나온다. 그래서 아래와 같이 일부러 이름이 같은 파일을 하나 더 넣어봤다.

~~~python
original = {1: 'a/1.jpg', 2: 'c/1.jpg'}
index = original.copy()
original[1] = 'b/1.jpg'
print([(k, index[k], v) for k, v in original.items() if index[k] != v])
~~~

결과는 [(1, 'a/1.jpg', 'b/1.jpg')]이다. 이 상태에서 썸네일을 다시 생성해도 조회하는 쪽이 a/1.jpg를 보고 있으면 계속 안 보인다.

## 파일을 이동하는 도중에 실패하면?

새 Key로 복사한 직후, 인덱스를 수정한 직후에 각각 중단해 본다. 첫 번째 경우에는 복사본이 하나 더 남고, 두 번째 경우에는 이전 파일이 하나 더 남는다. 둘 다 개수는 같으니 현재 조회 결과가 어느 쪽을 가리키는지 확인하고 정리해야 한다.

## 한 번 더 실행해보기

~~~python
for k, path in original.items():
    if index.get(k) != path:
        index[k] = path

print(index == original)
~~~

앞의 예제 뒤에 붙여서 실행하면 True가 나온다. 이 예제는 original에 있는 경로가 이미 복사됐다고 가정했다. 실제로는 복사한 파일을 정상적으로 읽을 수 있는지도 [PUT과 GET을 비교해서](/posts/rustfs-s3/) 확인한 다음 인덱스를 갱신해야 한다.
