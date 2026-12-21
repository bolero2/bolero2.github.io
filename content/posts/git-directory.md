{"title": "git -C로 commit 하면, 어느 Repository를 검사할까?", "date": "2026-12-21", "category": "Agents", "series": "Agent Project Kit", "order": 2, "topic": "개발 도구/Git Hook"}
## 0. Intro

프로젝트에서 commit 하기 전에, commit 하면 안 되는 파일이 포함되어 있는지 검사하는 기능을 [agent-project-kit](https://github.com/bolero2/agent-project-kit)에 추가해 두었다.

근데 아래 2개는 무슨 차이가 있을까?

~~~bash
cd project-b
git commit -m "update"
~~~

~~~bash
git -C project-b commit -m "update"
~~~

둘 다 project-b에서 commit 한다. 그럼 commit 하기 **전에** 실행되는 Agent의 Hook은 어디에서 실행될까?

## 1. 간단하게 확인해보기

우선, 임시 Directory에 2개의 Repository를 생성해보도록 하자.

~~~bash
mkdir -p project-a project-b
git init -q project-a
git init -q project-b

touch project-a/a.txt project-b/b.txt
git -C project-a add a.txt
git -C project-b add b.txt
cd project-a
~~~

각각 a.txt, b.txt 파일을 생성하고 git add까지 해두었다.

~~~bash
$ git diff --cached --name-only
a.txt

$ git -C ../project-b diff --cached --name-only
b.txt

$ pwd
.../project-a
~~~

당연한 결과이다. 그런데, 여기서 아래 명령어를 Claude Code에서 실행한다고 가정하자.

~~~bash
git -C ../project-b commit -m "add b.txt"
~~~

명령어 실행 전에 호출되는 Hook에서 그냥 git diff --cached --name-only를 실행하면?

**a.txt**가 나온다.

정작 commit 되는 것은 b.txt인데 엉뚱한 파일을 열심히 검사하고 있는 것이다…

## 2. -C 옵션이 2개라면?

~~~bash
$ git -C .. -C project-b diff --cached --name-only
b.txt
~~~

처음 -C .. 에서 상위 Directory로 이동하고, 그 위치에서 project-b로 이동한다. 마지막에 있는 project-b만 가져다 쓰면 현재 위치인 project-a 하위에서 project-b를 찾게 된다.

그래서 commit 명령어에 있는 -C 옵션을 순서대로 적용하여 검사할 Repository를 구하도록 수정하였다. 경로를 확정할 수 없는 경우에는 일단 실행을 중단하도록 했다.

## 3. Test

처음부터 project-b에 들어가서 테스트하면 위의 문제가 발생하지 않는다. 이게 좀 애매한 부분인데, 테스트할 때 **현재 위치와 commit 할 위치를 다르게** 두어야 한다.

[수정한 코드와 Test Case](https://github.com/bolero2/agent-project-kit/commit/5b9d4477b520248ed1ddf35068185d9861f7170c)를 보면 관련 Test Case를 8개 추가하였고, 수정 전 코드에서 이 중 6개가 실패했다.

참고로, 여기서 얘기한 Hook은 Git의 pre-commit이 아니고, Agent가 Shell 명령어를 실행하기 전에 호출하는 Hook이다.
