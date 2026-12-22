{"title": "Jenkins에서 변경된 서비스만 Docker 이미지로 빌드하기", "date": "2026-12-22", "category": "Systems", "topic": "배포"}
API 코드만 변경했는데 Jenkins에서 Worker의 Docker Image까지 다시 만들고 있다. 그럼 각 서비스의 폴더에 수정된 파일이 있는지만 확인하면 될까? 일단 두 서비스가 공통으로 사용하는 코드 하나를 수정해보자.

~~~python
inputs = {'api': {'api', 'shared'}, 'worker': {'worker', 'shared'}}
changed = {'shared'}
print([k for k, v in inputs.items() if changed & v])
~~~

공통 코드만 수정했더니 두 서비스가 모두 나왔다. 실제로는 Dockerfile에서 COPY하는 파일과 Build Context도 확인해야 한다. 예제의 shared를 상위 Directory에서 복사한다면 서비스 폴더 안의 변경만 보는 것으로는 부족하다.

## Jenkins에서 확인할 것

PR의 비교 기준과 배포의 비교 기준도 달라질 수 있다. 마지막 빌드가 실패했는데 직전 커밋과의 차이만 가져오면 실패했던 변경이 빠진다. 마지막으로 성공한 배포의 커밋부터 비교해보고, 기준을 확인하지 못했을 때는 필요한 빌드가 누락되지 않도록 한다.

## 파일을 지웠을 때

~~~bash
git diff --name-status --no-renames "$BASE_COMMIT" HEAD
~~~

여기서 BASE_COMMIT은 앞에서 정한 비교 기준이다. api 밑에 있던 파일을 worker 밑으로 옮긴 경우를 테스트해보자. 이름 변경 감지를 끄면 이전 경로의 삭제와 새 경로의 추가로 나온다. 새로운 파일이 생긴 쪽만 빌드하면 api 이미지에는 이미 지운 파일이 그대로 들어있을 수도 있다.
