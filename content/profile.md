## 🙋🏻‍♂️ 노 대 철 (Dae-Cheol, Noh) (kslej)

---

(Posts Archive : [https://www.notion.so/Posts-f1e00662053841fba67cc7e5f3402e66](https://www.notion.so/Posts-f1e00662053841fba67cc7e5f3402e66))

Hi! I'm Dae-Cheol, Noh. and <u>AI Engineer</u>.

I like image processing and computer vision, and I have studied for a long time, <br>
so Vision AI is my favorite among deep learning fields.

In addition to Vision AI, I’m also interested in Computer Graphics and GPU-Accelerating technologies. (Open ACC, Open MP etc.)

AI 개발자 및 연구원의 길을 걷고 있는, 앞으로도 걷고 싶은 노 대 철 입니다.

2018년 1월, 대학교 3학년 학부생 때부터 Computer Vision, Image Processing과 Vision AI를 공부해 왔습니다.<br>
컴퓨터 비전과 이미지 처리를 접하게된 이유는 학부생 시절 컴퓨터 그래픽스 수업을 들으면서 시각적으로 어떤 것을 만들고, 확인할 수 있는 이미지와 그래픽 쪽에 관심을 갖게 되었기 때문입니다.

그 당시에 학과 연구실에서 Tensorflow 1.X 버전을 사용하여 Vision AI 연구를 진행했고, 4편의 국내 학술지 논문 게재 및 정보과학회 수상 이력이 있습니다.

2020년 10월, 싸이버로지텍 회사의 인턴으로 들어가게 되었고, 내시경 이미지로부터 위암/대장암 진단을 위한 객체 탐지(Object Detection) 알고리즘 적용을 연구하였습니다. (YOLO, DetectoRS, EfficientDet 등의 SOTA 모델)

2021년 3월, 뉴럴웍스랩의 AI Engineer로 입사하여 MLOps를 위한 모델 연구 및 플랫폼 적용을 수행하였습니다.<br>
Image Classification, Object Detection, Semantic/Instance Segmentation, Generation, Pose Estimation  등 각종 Task에서 SOTA 수준의 모델들을 저희 플랫폼의 형식에 맞게 적용하는 업무를 하였습니다.

또한, 뉴럴웍스랩에서 Vision AI를 활용한 Lens-Free Cell Counter & Analyzer (with. SOL) 정부 과제를 주도적으로 수행하였습니다.

- AI를 활용하여 세포 계수(Counting) 및 해당 세포의 Live/Dead 여부 파악
- **해당 프로젝트는 동일 기간에 수행된 여러 NIPA 프로젝트 내에서 상위권에 랭크되었습니다!**

마지막으로, GOPIZZA 피자 프랜차이즈 회사 본사에서 자율주행 자동차의 피자 버전 AI Model 을 개발하였습니다. 뿐만 아니라, AI Model을 production 레벨까지 끌어올리기 위해 Python Backend, Infra 구축, Docker Container를 이용한 배포 및 자동화를 진행하였습니다.

---

## 현재 하는 일

**ML Engineer · Nota AI**  
[GitHub](https://github.com/kslej) · [개인 프로젝트](/projects/) · [기술 글](/)

Computer Vision 모델을 학습시키고, 이미지와 영상을 수집해 라벨을 붙이는 과정부터 학습 결과를 확인하는 데까지 필요한 도구를 개발하고 있습니다.

## 개발 경험

### 데이터 관리 및 학습 환경

- 파일 전송 후 등록 작업을 분리하고, 업로드가 중단됐을 때 어떤 파일을 다시 처리해야 하는지 확인하는 기능을 개발했습니다. [파일 업로드와 실패 복구](/posts/upload-timeout/)
- 데이터셋 복제와 버전 관리, pg_lake와 Apache Iceberg를 이용한 데이터 이관 및 조회 로직을 다뤘습니다. [이관 전후 데이터 비교](/posts/pg-lake-validation/) · [스냅샷과 동시성 제어](/posts/dataset-snapshot/)
- GPU 서버에 Kubernetes와 Kubeflow Pipelines 환경을 구성하고 학습 작업에 GPU와 스토리지를 연결했습니다. [설치 기록](/posts/kubeflow-gpu/)

### 개발 도구

- [Agent Project Kit](https://github.com/kslej/agent-project-kit)에서 Claude Code와 Codex의 [작업 인계](/posts/handoff/)와 프로젝트별 Skill 관리를 구현했습니다. [Git 명령을 검사하는 훅](/posts/git-directory/) · [Playwright로 QA 재현하기](/posts/playwright-qa/)

## 오픈소스 기여

RustFS의 FTPS 업로드를 Multipart 방식으로 변경하고 AMQP 알림에서 S3 Event를 읽는 구조를 수정했습니다. 두 변경 모두 원본 저장소에 병합됐습니다.

- [FTPS 파일 전송 시 메모리 사용량 제한 · #8064](https://github.com/rustfs/rustfs/pull/8064)
- [AMQP 알림의 Records 구조 수정 · #8066](https://github.com/rustfs/rustfs/pull/8066)
- [구현 과정과 경계값 테스트](/posts/rustfs-ftps-amqp/)

## 공부하고 있는 것

모델이 잘못 분류한 이미지와 비슷한 이미지들은 어떻게 분류했는지 궁금해서 [Model Atlas](https://github.com/kslej/model-atlas)를 개발하고 있습니다. [Feature와 오분류 결과 비교](/posts/model-atlas-errors/)

## 연구 프로젝트

- **2021.05 – 2021.11** · 온디바이스 환경에서 동작하는 세포 검출 및 계수 프로젝트
- **2020.10 – 2021.02** · 내시경 영상에서 병변을 찾고 병기를 분류하는 모델 개발

## 논문 및 수상

- 2020. 06 · [실시간 손끝 탐지를 위한 VGGNet 기반 객체 탐지 네트워크](https://github.com/kslej/kslej/blob/main/papers/%5B2020.06%5D%20%EC%8B%A4%EC%8B%9C%EA%B0%84%20%EC%86%90%EB%81%9D%20%ED%83%90%EC%A7%80%EB%A5%BC%20%EC%9C%84%ED%95%9C%20VGGNet%20%EA%B8%B0%EB%B0%98%20%EA%B0%9D%EC%B2%B4%20%ED%83%90%EC%A7%80%20%EB%84%A4%ED%8A%B8%EC%9B%8C%ED%81%AC.pdf)
- 2019. 12 · [Atrous Convolution과 Grad-CAM을 통한 손 끝 탐지](https://github.com/kslej/kslej/blob/main/papers/%5B2019.12%5D%20Atrous%20Convolution%EA%B3%BC%20Grad-CAM%EC%9D%84%20%ED%86%B5%ED%95%9C%20%EC%86%90%20%EB%81%9D%20%ED%83%90%EC%A7%80.pdf)
- 2018. 12 · [실시간 손 제스처 인식을 위한 덴스넷 기반 이중흐름 3차원 합성곱 신경망 구조](https://github.com/kslej/kslej/blob/main/papers/%5BKSC2018%5D%20%EC%8B%A4%EC%8B%9C%EA%B0%84%20%EC%86%90%20%EC%A0%9C%EC%8A%A4%EC%B2%98%20%EC%9D%B8%EC%8B%9D%EC%9D%84%20%EC%9C%84%ED%95%9C%20%EB%8D%B4%EC%8A%A4%EB%84%B7%20%EA%B8%B0%EB%B0%98%20%EC%9D%B4%EC%A4%91%ED%9D%90%EB%A6%84%203%EC%B0%A8%EC%9B%90%20%ED%95%A9%EC%84%B1%EA%B3%B1%20%EC%8B%A0%EA%B2%BD%EB%A7%9D%20%EA%B5%AC%EC%A1%B0.pdf)
- 2018. 12 · [이중흐름 3차원 합성곱 신경망 구조를 이용한 효율적인 손 제스처 인식 방법](https://github.com/kslej/kslej/blob/main/papers/%5B2018.12%5D%20%EC%9D%B4%EC%A4%91%ED%9D%90%EB%A6%84%203%EC%B0%A8%EC%9B%90%20%ED%95%A9%EC%84%B1%EA%B3%B1%20%EC%8B%A0%EA%B2%BD%EB%A7%9D%20%EA%B5%AC%EC%A1%B0%EB%A5%BC%20%EC%9D%B4%EC%9A%A9%ED%95%9C%20%ED%9A%A8%EC%9C%A8%EC%A0%81%EC%9D%B8%20%EC%86%90%20%EC%A0%9C%EC%8A%A4%EC%B2%98%20%EC%9D%B8%EC%8B%9D%20%EB%B0%A9%EB%B2%95.pdf)
- 2018. 12 · [Award Confirmation(수상 확인서)](https://github.com/kslej/kslej/blob/main/papers/Award_confirmation_KSC2018_20190215.pdf)
