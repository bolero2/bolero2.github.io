{"title": "Docker Compose 배포 설정과 헬스 체크 관리", "date": "2026-12-22", "category": "Systems", "topic": "배포"}
docker compose up을 실행했는데 API가 DB에 연결하지 못하고 종료됐다. 설정을 하나도 안 바꾸고 API만 다시 실행했더니 이번에는 잘 된다. 두 번째 실행까지 몇 초 사이에 뭐가 달라진 걸까?

~~~yaml
services:
  db:
    image: postgres:16
    environment:
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?set a test password}
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -h 127.0.0.1 -U postgres"]
      interval: 3s
      timeout: 2s
      retries: 10
~~~

실행 중인 Container 목록에 DB가 표시된다고 해서 DB 초기화가 끝났다는 의미는 아니다. API 쪽의 depends_on에서 db의 condition을 service_healthy로 설정하면 기동 시점에 이 검사를 활용할 수 있다.

## 연결이 됐는데도 실패한다면?

pg_isready로 확인한 건 연결을 받을 수 있는지까지다. API에 필요한 Table이 아직 없을 수 있다. 초기 Migration이 끝난 시점과 API가 처음 Query를 보낸 시점을 따로 남겨두면 두 경우를 구분할 수 있다. 실행 도중 연결이 끊기는 경우도 API 쪽에서 따로 처리해야 한다.

## 테스트

위의 예제에서는 API 대신 DB와 똑같은 이미지로 접속 상태만 확인해보자. services 아래에 db와 같은 깊이로 다음 내용을 추가하면 된다.

~~~yaml
  check:
    image: postgres:16
    depends_on:
      db:
        condition: service_healthy
    command: ["pg_isready", "-h", "db", "-U", "postgres"]
~~~

테스트용 비밀번호를 환경 변수로 지정하고 docker compose up check를 실행하면 된다. db의 healthcheck는 DB 안에서 실행되고, check는 별도 Container에서 서비스 이름인 db로 접속한다. 둘 중에서 두 번째만 실패한다면 네트워크와 서비스 이름부터 확인해보자.

[Docker Compose의 기동 순서](https://docs.docker.com/compose/how-tos/startup-order/)
