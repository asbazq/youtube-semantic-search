"""Run from the project root with python -m scripts.benchmark_chunk_length."""

import json
import os
import random
import re
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts.preprocess_captions import (
    combine_caption_segments,
    create_semantic_chunks,
    split_long_blocks,
)


# Each answer marker identifies a passage in the pre-chunked captions.
CASES = (
    ("jxGNvYztOF8", "손을 잡아 뜯는", "데드리프트 스트랩을 써도 팔 길이를 살리려면 어떻게 감아요?"),
    ("Vb3J7l0u1dA", "경갑을 한쪽씩", "데드리프트에서 흉추가 무너질 때 견갑 세팅을 어떻게 바꾸나요?"),
    ("lqeu0jiZJTw", "팔은 아무것도", "데드리프트에서 손으로 바벨을 들어 올리는 게 맞나요?"),
    ("YHL9mJkANIM", "1.5m 앞에", "데드리프트에서 몸통으로 힘을 받으려면 바닥 어디를 봐야 하나요?"),
    ("ZaKNWoeHFsk", "가슴을 튕겨", "벤치프레스에서 등이 잘 안 잡히면 가슴을 어떻게 움직여야 하나요?"),
    ("KBrhSquxf90", "아래 손꿈치 같이 먹어", "벤치프레스 손목보호대는 손바닥 아랫부분까지 덮어야 하나요?"),
    ("M4wDmC6k5Vo", "중심도 저절로", "스쿼트에서 중심이 뒤로 빠지는 걸 복압으로 잡을 수 있나요?"),
    ("hjjc3Y-0ZsY", "발바닥 전체를 누른", "로우바 스쿼트에서 뒤꿈치 쪽으로 치우친 체중을 어떻게 잡아요?"),
    ("tih3Z55goKY", "어깨가 뜨지 않도록", "시티드 로우에서 손잡이를 놓아줄 때 광배에 계속 힘을 걸려면?"),
    ("I_jef7hFBHA", "몸통이 중립이 된", "오버헤드프레스 끝에서 허리가 꺾이지 않으려면 몸통을 어떻게 유지하나요?"),
    ("D478pdpLdBM", "엄지 손가락 너무", "훅그립을 할 때 엄지를 너무 깊숙이 넣으면 어떻게 해야 하나요?"),
    ("d8_72-bW550", "중심이 유지되면서", "풀스쿼트는 얼마나 깊이 앉아야 하나요?"),
    ("jyvR8U5o3LA", "쉬는 시간 30초", "집에서 가벼운 덤벨로 이두 운동할 때 쉬는 시간과 세트 수는?"),
    ("jZZwiK1I5e0", "격일로 운동", "건강이 목적이면 근력 운동을 매일 해야 하나요?"),
    ("SWv8yOQ2ms8", "5개까지는 유의미하지", "70% 중량으로 운동하면 몇 번째 반복부터 유효한 자극이 오나요?"),
    ("do6Dq43IrF8", "다리 전체가 타이트한", "데드리프트 시작할 때 엉덩이 높이를 어떤 감각으로 잡아요?"),
    ("QNio3_JZavg", "처음부터 바로 스트랩", "데드리프트 워밍업부터 리프팅 스트랩을 차도 되나요?"),
    ("Ih-nSIJDOsw", "월요일은 내가", "스쿼트를 매일 하면 요일별로 운동 강도를 어떻게 나눠야 하나요?"),
    ("RbY3N8NDhv0", "가동범위가 줄어드는", "벤치프레스 그립을 넓히면 가동 범위와 견갑 고정이 어떻게 달라지나요?"),
    ("K9qh9_QKgjI", "손목뼈 전체로 무게를 받으면 됩니다", "벤치프레스에서 바벨 무게를 척골 한쪽에 얹어야 하나요?"),
    ("uToDoHrdxV0", "안 다치는 자세에서", "허리를 다치지 않으려면 스쿼트 자세와 복압 중 뭐부터 신경 써야 하나요?"),
    ("CqB023vTm38", "지구력 훈련을 2에서 3할", "소방관에게 권하는 근력 운동과 지구력 훈련의 비율은?"),
    ("0UVNINmU3mQ", "양동이 손잡이처럼", "스쿼트 준비 호흡에서 갈비뼈가 어떻게 움직여야 하나요?"),
    ("FmJGYvzd5xg", "어깨를 아래로 눌러", "등 상부보다 광배를 쓰는 시티드 로우는 어느 방향으로 당기나요?"),
    ("Bi8LxI44qNA", "등을 먼저 잡고", "몸이 뻣뻣해 벤치 아치가 안 나오면 엉덩이와 등을 어떤 순서로 세팅해요?"),
    ("nTiXO1NZ6so", "0.5초라도 멈춰", "오버헤드프레스에서 팔을 편 직후 잠깐 멈추는 게 도움이 되나요?"),
    ("wniZtBcrNuQ", "이두근의 이완은", "덤벨 컬에서 완전히 이완하려면 팔꿈치를 끝까지 펴야 하나요?"),
    ("Sg33vOQIGVo", "멀리 던지고 다시", "바벨 컬에서 이두가 수축하는 느낌을 반복 내내 어떻게 유지하나요?"),
    ("p3ah9NNwW3o", "신발끈이 오는", "펜들레이 로우 시작 자세에서 바벨을 발의 어느 지점에 둬요?"),
    ("QduaZ3Sc6Co", "견갑은 가만히", "오버헤드프레스에서 삼각근만 쓰면 왜 어깨가 찝히나요?"),
)

# Hold the cap at 50 for the main sweep and test its effect separately.
CONFIGS = ((15, 50), (20, 50), (25, 50), (30, 50), (40, 50), (25, 40), (25, 60), (30, 60))


def main():
    from argparse import ArgumentParser

    import numpy as np
    from sentence_transformers import SentenceTransformer

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    parser.add_argument("--distractors", type=int, help="Sample this many additional videos (default: all)")
    args = parser.parse_args()
    if args.distractors is not None and args.distractors < 0:
        parser.error("--distractors must be nonnegative")

    blocks = {}
    paths = sorted(Path("data/captions").glob("*.json"))
    for path in paths:
        match = re.search(r"_([A-Za-z0-9_-]{11})(?:&.*)?$", path.stem)
        if match is None:
            raise ValueError(f"Missing YouTube video ID: {path}")
        video_id = match[1]
        segments = json.loads(path.read_text(encoding="utf-8"))
        video_blocks = split_long_blocks(combine_caption_segments(segments, max_gap=0.5))
        if blocks.setdefault(video_id, video_blocks) != video_blocks:
            raise ValueError(f"Different captions for the same video ID: {video_id}")

    answers = []
    for video_id, marker, query in CASES:
        matching = [block for block in blocks[video_id] if marker in block["text"]]
        assert len(matching) == 1, (video_id, marker, len(matching))
        answers.append((video_id, matching[0], query))

    gold_ids = {video_id for video_id, _, _ in answers}
    candidates = sorted(set(blocks) - gold_ids)
    search_ids = set(blocks)
    if args.distractors is not None:
        search_ids = gold_ids.union(random.Random(25).sample(candidates, min(len(candidates), args.distractors)))
    experiments = {}
    all_texts = set()
    for target, cap in CONFIGS:
        corpus = []
        count = over_cap = words = 0
        durations = []
        for video_id, video_blocks in blocks.items():
            for chunk in create_semantic_chunks(video_blocks, target_length=target, max_length=cap):
                length = len(chunk["text"].split())
                count += 1
                over_cap += length > cap
                words += length
                durations.append(chunk["duration"])
                if video_id in search_ids:
                    corpus.append((video_id, chunk))
                    all_texts.add(chunk["text"])
        experiments[target, cap] = corpus, (count, words / count, median(durations), over_cap)

    print(f"{len(paths)} caption files, {len(blocks)} unique videos, {len(search_ids)} search videos, {len(answers)} queries, "
          f"{len(all_texts)} unique searchable chunks", flush=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    model = SentenceTransformer(args.model)
    timer = perf_counter()
    texts = sorted(all_texts)
    vectors = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    print(f"Embedding seconds: {perf_counter() - timer:.1f}, sequence limit: {model.max_seq_length}", flush=True)
    token_lengths = {}
    for start in range(0, len(texts), 128):
        batch = texts[start:start + 128]
        ids = model.tokenizer(batch, truncation=False, verbose=False)["input_ids"]
        token_lengths.update(zip(batch, map(len, ids)))
    indices = {value: index for index, value in enumerate(texts)}
    query_vectors = model.encode([query for _, _, query in answers], normalize_embeddings=True)

    print("target/cap | all_chunks | mean_words | median_sec | above_cap | search_chunks | truncated | "
          "Hit@1 | Hit@5 | MRR@5 | median_lead | Hit@5+lead<=5s")
    ranks_by_config = []
    for config, (corpus, (count, words, duration, over_cap)) in experiments.items():
        scores = query_vectors @ vectors[[indices[chunk["text"]] for _, chunk in corpus]].T
        truncated = sum(token_lengths[chunk["text"]] > model.max_seq_length for _, chunk in corpus)
        ranks = []
        leads = []
        for row, (expected_video, answer, _) in zip(scores, answers):
            # Match the semantic score cutoffs and fallback in search/semantic_search.py.
            top = np.argsort(-row, kind="stable")[:5]
            top = top[row[top] >= max(0.45, row[top[0]] - 0.12)] if row[top[0]] >= 0.45 else top[:3]
            for rank, index in enumerate(top, 1):
                video_id, chunk = corpus[index]
                if video_id == expected_video and answer in chunk["blocks"]:
                    ranks.append(rank)
                    leads.append(answer["start"] - chunk["start"])
                    break
            else:
                ranks.append(0)
                leads.append(None)
        assert all(lead is None or lead >= -0.001 for lead in leads)
        ranks_by_config.append(ranks)
        hits = sum(rank > 0 for rank in ranks)
        mrr = sum(1 / rank for rank in ranks if rank) / len(answers)
        median_lead = median([lead for lead in leads if lead is not None]) if hits else float("nan")
        close_hits = sum(lead is not None and lead <= 5 for lead in leads)
        print(f"{config[0]}/{config[1]} | {count} | {words:.2f} | {duration:.2f} | {over_cap} | "
              f"{len(corpus)} | {truncated} | {ranks.count(1)} | {hits} | {mrr:.3f} | "
              f"{median_lead:.2f} | {close_hits}")

    print("Video | Query | Ranks in configuration order (0 = miss)")
    for (video_id, _, query), ranks in zip(answers, zip(*ranks_by_config)):
        print(f"{video_id} | {query} | {' / '.join(map(str, ranks))}")


if __name__ == "__main__":
    main()
