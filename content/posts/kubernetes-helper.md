{"title": "Kubernetes 구축 스크립트와 Kubeflow 볼륨 관리", "date": "2026-12-22", "category": "Systems", "topic": "컨테이너"}
[Kubernetes와 Kubeflow Pipelines를 설치하면서](/posts/kubeflow-gpu/) 실행했던 명령어를 전부 한 파일에 넣어두면 다음에 서버 한 대를 추가할 때도 그 파일만 실행하면 될까?

처음 Cluster를 만들 때는 kubeadm init을 사용한다. 그런데 이미 만들어진 Cluster에 Worker Node를 한 대 더 붙이는 경우라면? 방금 설치했던 명령어 중에 다시 실행하면 안 되는 게 있다.

## 1. Node를 추가할 때

설치하면서 사용한 스크립트와 설정 파일을 정리할 때 Control Plane, Worker Node, Dashboard, Kubeflow와 설치 이후에 사용할 관리용 스크립트를 나눠두었다.

예를 들어 아래 두 명령어를 보자.

~~~bash
systemctl is-active kubelet
kubectl get nodes
~~~

첫 번째는 명령어를 실행한 장비에서 kubelet이 실행 중인지 확인한다. 두 번째는 현재 kubectl이 연결한 Cluster에 어떤 Node가 등록되어 있는지 확인한다. 그래서 Worker Node에서 첫 번째 명령어의 결과가 active라고 하더라도 두 번째 결과에 해당 장비가 Ready로 나오는지 따로 확인한다.

또 kubeconfig를 복사해둔 장비가 여러 대라면 아래 명령어부터 실행해보는 게 좋다.

~~~bash
kubectl config current-context
~~~

## 2. Pipeline을 실행하고 나면

설치할 때는 Pod가 잘 뜨는지만 확인했는데, Pipeline을 여러 번 실행하고 나면 이번에는 어떤 Volume을 사용하고 있는지 확인할 일이 생긴다.

~~~bash
kubectl get pvc -A -o custom-columns='NS:.metadata.namespace,CLAIM:.metadata.name,PV:.spec.volumeName,STATUS:.status.phase'
kubectl get pv -o custom-columns='PV:.metadata.name,NS:.spec.claimRef.namespace,CLAIM:.spec.claimRef.name,POLICY:.spec.persistentVolumeReclaimPolicy'
~~~

출력에서 필요한 부분만 가져와 임의의 이름을 붙여봤다.

~~~text
NS       CLAIM    PV          STATUS
demo     output   volume-a    Bound
test     output   volume-b    Bound

PV          NS      CLAIM    POLICY
volume-a    demo    output   Retain
volume-b    test    output   Delete
~~~

output을 검색하면 두 개가 나온다. PVC는 Namespace까지 같이 확인해야 한다. 더군다나 이 예제에서는 연결된 PV의 Reclaim Policy도 다르다.

예전에 만들어둔 관리용 코드에는 생성된 지 얼마나 지났는지 계산하는 부분이 있다. 그런데 생성된 지 오래된 Volume이 사용한 지 오래된 Volume일까? 오늘 실행한 Pipeline에서 한 달 전에 만든 PVC를 마운트할 수도 있다. 그래서 경과 일수만 출력해 놓고 보면 정작 확인하고 싶은 부분이 빠진다.

여기서는 조회하는 명령어만 정리했다. 현재 실행 중인 Pod가 참조하는지, 다음 실행 때 다시 쓸 결과가 들어 있는지까지 확인하는 것은 별개의 작업이다.
