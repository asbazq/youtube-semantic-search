"""SentenceTransformer의 문장 임베딩 과정을 PyTorch로 풀어 쓴 모듈.

``SentenceTransformer.encode(texts)`` 내부의 핵심 과정을 명시적으로 수행한다.

1. tokenizer가 문장을 토큰 ID와 attention mask로 바꾼다.
2. Transformer 본체가 각 토큰을 문맥이 반영된 벡터로 바꾼다.
3. padding을 제외한 토큰 벡터의 평균으로 문장 벡터를 만든다.
4. 문장 벡터를 L2 정규화해 코사인 유사도 계산에 적합하게 만든다.

여기서 Transformer 본체는 SentenceTransformer 전체와 같은 말이 아니다.
SentenceTransformer는 대략 ``Transformer 본체 + Pooling + Normalize``를 묶어서
문장 임베딩을 쉽게 생성하도록 만든 구조다. 이 파일은 그 세 부분을 따로 보여 준다.

이 코드는 모델을 새로 학습(fine-tuning)하는 코드가 아니라, 이미 학습된 모델로
임베딩을 생성하는 추론(inference) 코드다.
"""

from typing import List, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


# Hugging Face Hub에 등록된 모델의 저장소 이름이다. 한국어를 포함한 다국어
# 문장을 의미에 따라 비교할 수 있도록 학습된 SentenceTransformer 모델이다.
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# 한 번의 순전파에 함께 넣을 문장 수다. 배치가 크면 대체로 처리량은 좋아지지만
# input tensor와 중간 activation이 커지므로 GPU/CPU 메모리를 더 많이 사용한다.
DEFAULT_BATCH_SIZE = 32

# 문장 하나가 가질 수 있는 최대 토큰 수다. 이보다 긴 입력은 tokenizer가 뒤를
# 잘라낸다(truncation). '문자 수'가 아니라 tokenizer가 나눈 '토큰 수'다.
DEFAULT_MAX_LENGTH = 128


def mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """padding을 제외한 토큰 벡터의 평균으로 문장 벡터를 만든다.

    Transformer 본체는 문장 전체를 나타내는 벡터 하나를 바로 반환하지 않는다.
    문장을 구성하는 각 토큰마다 벡터 하나씩 반환한다. mean pooling은 이렇게 나온
    여러 토큰 벡터의 평균을 계산하여 문장 전체를 대표하는 벡터 하나를 만든다.

    Args:
        token_embeddings: Transformer의 마지막 hidden state. shape은
            ``(batch_size, sequence_length, hidden_size)``다. 배치의 각 문장 안에
            있는 모든 토큰마다 ``hidden_size``차원 벡터가 하나씩 있다.
        attention_mask: 실제 토큰은 1, padding 토큰은 0인 tensor. shape은
            ``(batch_size, sequence_length)``다.

    Returns:
        문장마다 하나의 평균 벡터. shape은 ``(batch_size, hidden_size)``다.

    단순히 ``token_embeddings.mean(dim=1)``을 사용하면 짧은 문장을 배치 길이에
    맞추려고 추가한 padding까지 평균에 포함된다. 따라서 attention mask로 padding
    위치를 0으로 만든 뒤 실제 토큰 개수로만 나눈다.

    작은 숫자로 본 계산 예시::

        token_embeddings = [       attention_mask = [1, 1, 0]
            [1.0,   2.0],  # 실제 토큰 1
            [3.0,   4.0],  # 실제 토큰 2
            [100.0, 100.0] # 길이를 맞추기 위한 PAD
        ]

        1. mask를 각 벡터 원소에 맞게 펼친다.
           [1, 1, 0] -> [[1, 1], [1, 1], [0, 0]]
        2. 곱해서 PAD 벡터를 0으로 만든다.
           [[1, 2], [3, 4], [100, 100]] * mask
           = [[1, 2], [3, 4], [0, 0]]
        3. 토큰 방향으로 합한다: [1, 2] + [3, 4] = [4, 6]
        4. 실제 토큰 수 2로 나눈다: [4, 6] / 2 = [2, 3]

    따라서 이 예시의 최종 문장 벡터는 ``[2, 3]``이다.

    평균을 내면 단어의 의미가 사라지지 않는가?
    --------------------------------------------
    여기서 평균을 내는 대상은 tokenizer가 처음 만든 단순한 단어 벡터가 아니다.
    Transformer의 attention 층을 모두 통과하여 주변 문맥이 이미 반영된 토큰
    벡터들이다. 예를 들어 ``"스쿼트할 때 허리를 펴야 합니다"``에서 ``"허리"``의
    출력 벡터에는 ``"스쿼트"``, ``"펴야"`` 같은 주변 토큰의 정보도 반영된다.

    따라서 각 토큰 벡터는 자기 토큰만 고립해서 표현하지 않고, 문장 전체를 보면서
    해석된 토큰의 의미를 표현한다. 이런 문맥화된 토큰 벡터들을 평균 내면 여러
    토큰이 공통으로 담고 있는 문장 전체의 정보를 하나의 벡터로 모을 수 있다.

    물론 아무 Transformer의 출력을 무조건 평균 낸다고 항상 좋은 문장 벡터가 되는
    것은 아니다. 이 프로젝트에서 사용하는 SentenceTransformer 모델은 학습할 때도
    Transformer 출력에 mean pooling을 적용한 문장 벡터를 기준으로, 의미가 비슷한
    문장은 가까워지고 의미가 다른 문장은 멀어지도록 훈련되었다. 그러므로 여기서는
    모델이 학습될 때 사용한 것과 같은 mean pooling 방식을 따라야 한다.

    평균 과정에서 각 토큰의 개별 위치와 세부 정보 일부는 압축되어 사라질 수 있다.
    대신 길이가 서로 다른 모든 문장을 동일한 H차원 벡터 하나로 만들 수 있고,
    검색어 벡터와 자막 청크 벡터를 빠르게 비교할 수 있다. 즉, 원문을 완벽하게
    복원하기 위한 벡터가 아니라 문장 간 의미 유사도를 비교하기 위한 요약 벡터다.
    """

    # 이 함수에서 계속 등장하는 B, S, H의 의미는 다음과 같다.
    #
    # B (batch size)      = 한 번에 모델로 처리하는 문장 개수
    # S (sequence length) = 한 문장에 마련된 토큰 칸의 개수
    #                       배치 안의 짧은 문장은 남는 칸을 PAD로 채운다.
    # H (hidden size)     = 토큰 하나를 표현하는 벡터 안의 숫자 개수
    #
    # 예: 문장 2개를 처리하고, 각 문장에 토큰 칸이 3개이며, 각 토큰 벡터가
    # 숫자 2개로 구성되었다면 B=2, S=3, H=2이고 shape은 (2, 3, 2)다.
    #
    # 원래 attention_mask에는 토큰마다 실제 토큰인지 여부만 표시하면 되므로
    # shape이 (B, S)다. 예를 들어 아래 mask는 문장이 두 개라는 뜻이다.
    #
    #     [[1, 1, 1],   첫 문장: 실제 토큰 3개
    #      [1, 0, 0]]   둘째 문장: 실제 토큰 1개와 PAD 2개
    #
    # 하지만 곱할 대상 token_embeddings는 각 토큰이 H차원 벡터이므로 (B, S, H)다.
    # 따라서 mask도 같은 차원 수로 바꿔야 한다.
    #
    # unsqueeze(-1): (B, S) -> (B, S, 1)
    #   예: [1, 0, 0] -> [[1], [0], [0]]
    #   -1은 맨 마지막 위치에 크기 1인 차원을 하나 추가하라는 뜻이다.
    #
    # expand: (B, S, 1) -> (B, S, H)
    #   H=2라면 [[1], [0], [0]] -> [[1, 1], [0, 0], [0, 0]]
    #   H축에 새로운 의미가 생긴 것이 아니다. 토큰 벡터의 모든 숫자에 동일한
    #   0 또는 1을 곱하기 위해 표시를 반복한 것이다. expand는 실제 값을 여러 번
    #   복사하지 않고 같은 값을 바라보는 view를 만들어 메모리를 아낀다.
    #
    # 마지막 to(dtype)는 정수 mask를 token_embeddings와 같은 실수 자료형으로
    # 맞춘다. 이제 두 tensor는 shape과 dtype이 맞으므로 원소별 곱셈이 가능하다.
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)

    # 같은 위치의 숫자끼리 곱한다. 실제 토큰은 1을 곱해 그대로 두고, PAD 토큰은
    # 0을 곱해 벡터 전체를 0으로 만든다.
    #
    # dim=1은 (B, S, H)에서 두 번째 차원 S, 즉 '토큰 방향'을 뜻한다.
    # 각 문장 안의 토큰 벡터들을 모두 더하면 S축이 사라져 (B, H)가 된다.
    #
    #     (B, S, H) --sum(dim=1)--> (B, H)
    #
    # B개의 문장은 그대로 유지되고, 각 문장마다 합산된 H차원 벡터가 하나 남는다.
    summed = torch.sum(token_embeddings * mask, dim=1)

    # 이번에는 mask 자체를 같은 토큰 방향(dim=1)으로 더해 실제 토큰 수를 센다.
    # 예를 들어 [[1, 1], [1, 1], [0, 0]]의 합은 [2, 2]다. 실제 토큰이 2개라는
    # 같은 값이 H개의 벡터 위치마다 들어 있어 summed의 각 숫자를 나눌 수 있다.
    #
    # clamp(min=1e-9)는 mask가 전부 0인 비정상 입력에서도 분모가 0이 되지 않게
    # 하는 안전장치다. 0으로 나누면 NaN 또는 inf가 생길 수 있다.
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)

    # PyTorch는 (B, H)의 같은 위치끼리 나눈다.
    # (실제 토큰 벡터의 합) / (실제 토큰 수) = 문장을 대표하는 평균 벡터
    # 입력 (B, S, H)에서 토큰 축 S가 사라지고 최종 출력 shape은 (B, H)가 된다.
    return summed / counts


class TextEmbedder:
    """Hugging Face 구성요소로 SentenceTransformer의 추론 단계를 직접 수행한다."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str | None = None,
    ) -> None:
        # batch_size와 max_length는 encode에서 배치 분할과 tokenizer 설정에 쓰인다.
        self.batch_size = batch_size
        self.max_length = max_length

        # device를 지정하지 않으면 현재 환경에서 사용할 수 있는 가속 장치를 고른다.
        # torch.device는 "cpu", "cuda", "mps" 문자열을 PyTorch device로 바꾼다.
        self.device = torch.device(device or self._default_device())

        # tokenizer는 문자열을 모델이 이해하는 정수 토큰 ID로 바꾼다.
        # AutoTokenizer는 model_name의 설정에서 알맞은 tokenizer 클래스를 고른다.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # AutoModel은 SentenceTransformer 전체가 아니라 그 안의 Transformer 본체를
        # 불러온다. 이 모델의 경우 실제 본체는 MPNet이다. 따라서 아래 self.model은
        # 토큰별 벡터를 만들지만 문장 벡터를 완성하지는 않는다. 문장 벡터를 만드는
        # pooling과 normalize는 encode() 아래쪽에서 우리가 직접 실행한다.
        #
        # .to()는 모델 parameter를 선택한 CPU/GPU/MPS 메모리로 옮긴다. 입력 tensor도
        # 반드시 같은 장치에 있어야 연산할 수 있다.
        self.model = AutoModel.from_pretrained(model_name).to(self.device)

        # dropout처럼 학습할 때만 필요한 무작위 동작을 끈다. eval() 자체는 gradient
        # 계산까지 끄지는 않으므로 encode에서 inference_mode도 별도로 사용한다.
        self.model.eval()

    @staticmethod
    def _default_device() -> str:
        """CUDA GPU, Apple Silicon GPU, CPU 순서로 사용 가능한 장치를 선택한다."""

        # NVIDIA GPU와 CUDA 지원 PyTorch가 설치된 환경이다.
        if torch.cuda.is_available():
            return "cuda"

        # MPS는 Apple Silicon Mac의 GPU backend다. getattr를 쓰면 backends.mps가
        # 존재하지 않는 구버전 PyTorch에서도 AttributeError가 발생하지 않는다.
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        """입력 문장마다 L2 정규화된 임베딩 하나를 반환한다.

        SentenceTransformer의 ``model.encode(texts, normalize_embeddings=True)``에
        대응한다. 반환값은 JSON 직렬화와 DB 저장이 쉬운 ``list[list[float]]``이며,
        바깥 list의 순서는 입력 문장 순서와 같다.
        """

        # 빈 입력은 tokenizer/model에 전달하지 않고 같은 의미의 빈 결과를 반환한다.
        if not texts:
            return []

        embeddings: List[List[float]] = []

        # 추론에는 역전파가 필요 없다. inference_mode는 autograd가 계산 그래프와
        # gradient용 중간값을 저장하지 않게 해 메모리 사용과 실행 비용을 줄인다.
        with torch.inference_mode():
            # 전체 문장을 batch_size개씩 나눈다. 문장 70개, batch_size=32라면
            # [0:32], [32:64], [64:70]의 세 배치로 모델을 호출한다.
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])

                # 대표 출력은 input_ids와 attention_mask이며 둘 다 shape (B, S)다.
                # - input_ids: 각 토큰이 tokenizer 어휘 사전에서 갖는 정수 번호
                # - attention_mask: 실제 토큰=1, 길이를 맞춘 padding=0
                # input ID 숫자 자체의 크기에는 의미가 없다. 단어 사전에서 해당
                # 토큰의 벡터를 찾기 위한 주소와 비슷하다.
                #
                # preprocess에서 만든 '청크'와 여기서 말하는 '토큰'도 서로 다르다.
                # 청크는 검색 결과 하나가 될 문장 덩어리이고, 토큰은 그 문자열을
                # Transformer가 계산할 수 있도록 더 작게 나눈 단어 또는 단어 조각이다.
                # padding=True는 현재 배치에서 가장 긴 문장에 길이를 맞춘다.
                # truncation/max_length는 너무 긴 문장을 최대 길이에서 자른다.
                # return_tensors="pt"는 결과를 PyTorch tensor로 반환한다.
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                # tokenizer 출력은 기본적으로 CPU tensor다. 모델과 입력의 device가
                # 다르면 연산할 수 없으므로 모두 모델 device로 옮긴다. 모델에 따라
                # token_type_ids 같은 key도 있을 수 있어 dict 전체에 적용한다.
                encoded = {key: value.to(self.device) for key, value in encoded.items()}

                # **encoded는 dict를 keyword argument로 펼친다. last_hidden_state의
                # shape은 (B, S, H)이며 각 토큰의 문맥 벡터다. 같은 단어도 주변 문맥이
                # 다르면 이 단계에서 서로 다른 벡터가 될 수 있다.
                output = self.model(**encoded)

                # 토큰 단위 (B, S, H) 출력을 문장 단위 (B, H)로 축약한다.
                # SentenceTransformer 구성의 Pooling(mean) 모듈에 해당하는 단계다.
                pooled = mean_pooling(output.last_hidden_state, encoded["attention_mask"])

                # 각 행(문장 벡터)의 L2 norm이 1이 되도록 정규화한다. 정규화한 두
                # 벡터의 내적은 코사인 유사도와 같아져 의미 유사도 검색이 간단해진다.
                # p=2는 유클리드 길이, dim=1은 hidden/embedding 차원(H)을 뜻한다.
                normalized = F.normalize(pooled, p=2, dim=1)

                # GPU/MPS tensor를 CPU로 옮긴 뒤 JSON 저장 가능한 Python list로
                # 바꾼다. extend를 써서 배치 결과를 입력과 같은 순서로 이어 붙인다.
                embeddings.extend(normalized.cpu().tolist())

        return embeddings
