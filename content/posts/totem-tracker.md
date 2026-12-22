{"title": "Shaman Totem Tracker 개발 시 같은 토템의 남은 시간 표시하기", "date": "2026-12-22", "category": "Dev", "topic": "개발 도구"}
게임을 하다가 주술사가 설치한 토템이 몇 초 남았는지 한 곳에서 보고 싶어서 [Shaman Totem Tracker](https://github.com/bolero2/ShamanTotemTracker)를 만들었다.

단축바에 있는 아이콘을 보면 다시 사용할 수 있는지는 알 수 있다. 그런데 이미 사용한 토템이 언제 사라지는지 궁금하다면? 게다가 같은 토템을 두 개 설치할 수 있다.

## 같은 이름으로 저장하면

남은 시간을 계산하는 부분만 Python으로 옮겨서 간단하게 작성해보자. 아래 시간은 설명을 위해 임의로 정했다.

~~~python
active = [
    (2, 'heal', 10, 15),
    (1, 'heal', 14, 15),
]
now = 20
print({name: start + duration - now
       for slot, name, start, duration in active})
~~~

결과는 {'heal': 9}이다. 먼저 설치한 토템은 5초가 더 남았는데 벌써 사라졌다.

~~~python
for slot, name, start, duration in sorted(active, key=lambda t: t[2]):
    left = start + duration - now
    if left > 0:
        print(slot, name, left)
~~~

~~~text
2 heal 5
1 heal 9
~~~

이번엔 2번이 먼저 나왔다. 2번에 있는 토템을 먼저 설치했기 때문이다. now를 25로 바꿔보면 1번에 있는 토템만 4초가 남는다.

그래서 화면에서도 사용 가능한 토템을 보여주는 부분과 현재 설치되어 있는 토템을 보여주는 부분을 나눴다. 전자는 같은 스킬을 한 번만 보여주면 되고, 후자는 같은 그림이 두 번 나와야 한다. 아이콘이 중복으로 보인다고 하나를 지워버리면 처음에 보려고 했던 남은 시간을 또 알 수 없게 된다.
