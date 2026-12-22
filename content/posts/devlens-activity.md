{"title": "DevLens의 저장소 활동 분석과 포트폴리오 생성", "date": "2026-12-22", "category": "Dev", "topic": "개발 도구"}
[DevLens](https://github.com/bolero2/DevLens)는 GitHub에서 작업한 내용을 모아서 포트폴리오로 정리하는 프로젝트이다. 같은 프로젝트를 두 계정에서 조회하면 Commit이 두 번 잡힐 수 있다. 그럼 SHA만 가지고 중복을 제거하면 될까?

~~~python
events = [('original', 'abc'), ('fork', 'abc'), ('fork', 'def')]
print(len(set(events)), len({sha for repo, sha in events}))
~~~

저장소별로 보면 3건, 같은 Commit을 한 번씩만 세면 2건이다. 어느 쪽이 맞는지는 화면에서 뭘 보여줄지에 따라 달라진다.

## 포트폴리오에 표시할 내용

PR 하나를 작업하면서 Commit을 10개 만들었다고 기능 10개를 개발한 것은 아니다. PR을 기준으로 변경 내용과 검증 방법을 묶고, 그중 공개할 수 있는 항목만 별도로 선택하는 편이 읽기 좋다. 비공개 저장소의 Commit 메시지는 요약문에도 그대로 노출되지 않는지 확인해야 한다.

## 실제 예를 들어보자

RustFS에 기여한 내용을 정리하면서 [FTPS 관련 PR](https://github.com/rustfs/rustfs/pull/8064)과 [AMQP 관련 PR](https://github.com/rustfs/rustfs/pull/8066)을 확인했다. 전자는 파일을 업로드하는 방식, 후자는 업로드 결과를 받아보는 쪽에 대한 내용이다.

한쪽에는 구현을 보완한 Commit이 있고 다른 쪽에는 테스트를 수정한 Commit이 있다. 이걸 Commit별로 한 줄씩 보여주는 것과 [파일 업로드](/posts/rustfs-ftps-amqp/)와 [이벤트 전달](/posts/rustfs-amqp/)로 묶어서 설명하는 것을 비교해보면 어떤 기준으로 정리할지 조금 더 명확해진다.

## 달력에서 확인해보기

DevLens에 Calendar와 Gantt 화면을 추가하면서 같은 작업을 여러 날짜에 걸쳐 표시하는 경우도 생겼다. 월요일에 시작해서 수요일에 끝낸 작업을 날짜별로 열어보면 세 번 나온다. 이걸 그대로 더하면 일주일 동안 세 개를 완료한 것이 된다.

일정에 표시할 때는 시작일과 종료일 사이에 해당 날짜가 있는지를 보고, 완료한 일을 셀 때는 실제 완료한 날짜와 작업 ID를 보면 된다. 모바일 화면에서 하루씩 넘겨 볼 때와 일주일을 한 번에 볼 때의 합계도 이렇게 비교해 볼 수 있다.
