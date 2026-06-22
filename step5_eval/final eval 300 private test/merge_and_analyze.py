"""
Merge & analyze kết quả eval từ 3 file (Private Test 300 câu).

Input:
    responses_baseline.json + scores_baseline.json
    responses_sft.json + scores_sft.json
    responses_sft_kto.json + scores_sft_kto.json

Output:
    summary.json                    - full kết quả + breakdown
    summary.csv                     - bảng overall
    breakdown_difficulty.csv        - theo độ khó
    breakdown_bloom.csv             - theo Bloom level
    breakdown_question_type.csv     - theo loại câu hỏi
"""

import json
import os
import sys
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path


# config
INPUT_DIR = 'D:/THESIS/300-private-test/input'
OUTPUT_DIR = 'D:/THESIS/300-private-test/output'

MODELS = ['baseline', 'sft', 'sft_kto']
CRITERIA = ['relevance', 'legal_citation', 'reasoning_accuracy', 'conclusion_accuracy']
LABELS = {
    'relevance': 'Relevance',
    'legal_citation': 'Legal Citation',
    'reasoning_accuracy': 'Reasoning Accuracy',
    'conclusion_accuracy': 'Conclusion Accuracy',
    'overall': 'OVERALL',
}


# helpers
def load_json(path):
    if not os.path.exists(path):
        print(f'Không tìm thấy {path}')
        sys.exit(1)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def aggregate(scores):
    """Tính % 4 tiêu chí + overall."""
    if not scores:
        return {c: 0.0 for c in CRITERIA + ['overall', 'n']}
    agg = {c: sum(s.get(c, 0) for s in scores) * 100 / len(scores) for c in CRITERIA}
    agg['overall'] = statistics.mean(agg.values())
    agg['n'] = len(scores)
    return agg


def aggregate_by_group(scores, group_key):
    """Aggregate theo từng group (vd hard/medium cho difficulty_level)."""
    groups = defaultdict(list)
    for s in scores:
        g = s.get(group_key)
        if g is not None:
            groups[g].append(s)
    return {g: aggregate(items) for g, items in groups.items()}


# load + verify
def load_all():
    data = {}
    for name in MODELS:
        responses = load_json(f'{INPUT_DIR}/responses_{name}.json')
        scores = load_json(f'{INPUT_DIR}/scores_{name}.json')
        data[name] = {'responses': responses, 'scores': scores}
        print(f'  {name:<10}: responses={len(responses)}, scores={len(scores)}')

    # verify cùng 300 câu, cùng idx
    n_resp = {name: len(d['responses']) for name, d in data.items()}
    n_scores = {name: len(d['scores']) for name, d in data.items()}
    if len(set(n_resp.values())) != 1:
        print(f'WARN: số responses khác nhau: {n_resp}')
    if len(set(n_scores.values())) != 1:
        print(f'WARN: số scores khác nhau: {n_scores}')

    base_idx = [r['idx'] for r in data['baseline']['responses']]
    for name in ['sft', 'sft_kto']:
        other_idx = [r['idx'] for r in data[name]['responses']]
        if base_idx != other_idx:
            print(f'WARN: idx của {name} khác baseline')
        else:
            print(f'  idx của {name} khớp baseline ({len(other_idx)} câu)')

    # verify metadata fields
    sample = data['baseline']['scores'][0]
    for f in ['difficulty_level', 'bloom_level', 'question_type']:
        if f not in sample:
            print(f'WARN: scores thiếu field {f}')

    # in phân bố
    diff_dist = Counter(s.get('difficulty_level') for s in data['baseline']['scores'])
    bloom_dist = Counter(s.get('bloom_level') for s in data['baseline']['scores'])
    qtype_dist = Counter(s.get('question_type') for s in data['baseline']['scores'])
    print(f'\nPhân bố test set:')
    print(f'  difficulty:    {dict(diff_dist)}')
    print(f'  bloom_level:   {dict(bloom_dist)}')
    print(f'  question_type ({len(qtype_dist)} loại): {dict(qtype_dist.most_common())}')

    return data


# in bảng overall
def print_overall(aggs):
    print('\n' + '-' * 90)
    print('BẢNG 1: OVERALL - VLSP Private Test Syllogism (300 câu)')
    print('-' * 90)
    b, s, k = aggs['baseline'], aggs['sft'], aggs['sft_kto']
    print(f'{"Tiêu chí":<25}{"Baseline":>12}{"SFT":>12}{"SFT+KTO":>12}{"Δ KTO/SFT":>14}{"Δ KTO/BL":>12}')
    print('-' * 90)
    for c in CRITERIA:
        print(f'{LABELS[c]:<25}{b[c]:>10.2f}%{s[c]:>10.2f}%{k[c]:>10.2f}%'
              f'{k[c]-s[c]:>+12.2f}%{k[c]-b[c]:>+10.2f}%')
    print('-' * 90)
    print(f'{"OVERALL":<25}{b["overall"]:>10.2f}%{s["overall"]:>10.2f}%{k["overall"]:>10.2f}%'
          f'{k["overall"]-s["overall"]:>+12.2f}%{k["overall"]-b["overall"]:>+10.2f}%')
    print('-' * 90)


# in bảng breakdown theo group
def print_breakdown(b, s, k, label, table_num):
    print('\n' + '-' * 90)
    print(f'BẢNG {table_num}: BREAKDOWN theo {label}')
    print('-' * 90)
    print(f'{"Nhóm":<22}{"n":>5}{"Baseline":>11}{"SFT":>11}{"SFT+KTO":>11}'
          f'{"Δ KTO/SFT":>13}{"Δ KTO/BL":>11}')
    print('-' * 90)
    keys = sorted(b.keys(), key=lambda x: -b[x]['n'])
    for g in keys:
        n = b[g]['n']
        bo, so, ko = b[g]['overall'], s[g]['overall'], k[g]['overall']
        print(f'{str(g):<22}{n:>5}{bo:>9.2f}%{so:>9.2f}%{ko:>9.2f}%'
              f'{ko-so:>+11.2f}%{ko-bo:>+9.2f}%')
    print('-' * 90)


# save CSV
def save_csv_overall(aggs, path):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Tiêu chí', 'Baseline', 'SFT', 'SFT + KTO',
                    'Δ KTO vs SFT', 'Δ KTO vs Baseline'])
        for c in CRITERIA + ['overall']:
            b, s, k = aggs['baseline'][c], aggs['sft'][c], aggs['sft_kto'][c]
            w.writerow([LABELS[c], f'{b:.2f}', f'{s:.2f}', f'{k:.2f}',
                        f'{k-s:+.2f}', f'{k-b:+.2f}'])


def save_csv_breakdown(b, s, k, group_label, path):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow([group_label, 'n', 'Baseline', 'SFT', 'SFT + KTO',
                    'Δ KTO vs SFT', 'Δ KTO vs Baseline'])
        keys = sorted(b.keys(), key=lambda x: -b[x]['n'])
        for g in keys:
            w.writerow([g, b[g]['n'],
                        f'{b[g]["overall"]:.2f}',
                        f'{s[g]["overall"]:.2f}',
                        f'{k[g]["overall"]:.2f}',
                        f'{k[g]["overall"]-s[g]["overall"]:+.2f}',
                        f'{k[g]["overall"]-b[g]["overall"]:+.2f}'])


# main
def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # load + verify
    data = load_all()

    # aggregate overall
    aggs = {name: aggregate(d['scores']) for name, d in data.items()}
    print_overall(aggs)

    # aggregate breakdown theo 3 chiều
    breakdowns = {}
    for key in ['difficulty_level', 'bloom_level', 'question_type']:
        breakdowns[key] = {name: aggregate_by_group(d['scores'], key) for name, d in data.items()}

    # breakdown 1: difficulty
    diff_b, diff_s, diff_k = (breakdowns['difficulty_level'][n] for n in MODELS)
    print_breakdown(diff_b, diff_s, diff_k, 'DIFFICULTY (hard/medium)', 2)

    # chi tiết 4 tiêu chí theo difficulty
    print(f'\nChi tiết 4 tiêu chí theo difficulty:')
    for g in sorted(diff_b.keys(), key=lambda x: -diff_b[x]['n']):
        print(f'\n  [{g.upper()}] (n={diff_b[g]["n"]})')
        print(f'    {"Tiêu chí":<22}{"Baseline":>11}{"SFT":>11}{"SFT+KTO":>11}')
        for c in CRITERIA:
            print(f'    {LABELS[c]:<22}{diff_b[g][c]:>9.2f}%{diff_s[g][c]:>9.2f}%{diff_k[g][c]:>9.2f}%')

    # breakdown 2: bloom level
    bloom_b, bloom_s, bloom_k = (breakdowns['bloom_level'][n] for n in MODELS)
    print_breakdown(bloom_b, bloom_s, bloom_k, 'BLOOM LEVEL', 3)

    # insight: bloom level nào KTO cải thiện mạnh nhất so baseline
    max_gain = max(bloom_b.keys(), key=lambda g: bloom_k[g]['overall'] - bloom_b[g]['overall'])
    gain = bloom_k[max_gain]['overall'] - bloom_b[max_gain]['overall']
    print(f'\nINSIGHT: KTO cải thiện nhất ở Bloom "{max_gain}" '
          f'(+{gain:.2f}% so Baseline, n={bloom_b[max_gain]["n"]})')

    # breakdown 3: question type
    qt_b, qt_s, qt_k = (breakdowns['question_type'][n] for n in MODELS)
    print_breakdown(qt_b, qt_s, qt_k, 'QUESTION TYPE', 4)

    # top 3 question_type cải thiện mạnh
    ranked = sorted(qt_b.keys(), key=lambda g: qt_k[g]['overall'] - qt_b[g]['overall'], reverse=True)
    print(f'\nTOP 3 question_type KTO cải thiện mạnh nhất:')
    for i, g in enumerate(ranked[:3], 1):
        gain = qt_k[g]['overall'] - qt_b[g]['overall']
        print(f'  {i}. {g:<22} +{gain:.2f}% (n={qt_b[g]["n"]})')

    # save summary.json
    summary = {
        'overall': aggs,
        'delta_kto_vs_sft_overall': aggs['sft_kto']['overall'] - aggs['sft']['overall'],
        'delta_kto_vs_baseline_overall': aggs['sft_kto']['overall'] - aggs['baseline']['overall'],
        'breakdowns': breakdowns,
        'settings': {
            'precision': 'BF16',
            'do_sample': False,
            'repetition_penalty': 1.0,
            'max_new_tokens': 1200,
            'enable_thinking': False,
            'system_prompt': None,
            'judge': 'gpt-4o-mini',
            'judge_temp': 0.1,
            'test_set': 'VLSP Private Test 300 syllogism questions',
        },
        'disclaimer': 'Eval Private Test 300 câu + gpt-4o-mini judge tự cấu hình. Khác giao thức BTC VLSP.',
    }
    with open(f'{OUTPUT_DIR}/summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # save 4 CSV
    save_csv_overall(aggs, f'{OUTPUT_DIR}/summary.csv')
    save_csv_breakdown(diff_b, diff_s, diff_k, 'Difficulty', f'{OUTPUT_DIR}/breakdown_difficulty.csv')
    save_csv_breakdown(bloom_b, bloom_s, bloom_k, 'Bloom Level', f'{OUTPUT_DIR}/breakdown_bloom.csv')
    save_csv_breakdown(qt_b, qt_s, qt_k, 'Question Type', f'{OUTPUT_DIR}/breakdown_question_type.csv')

    print(f'\nĐã lưu {OUTPUT_DIR}:')
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(f'{OUTPUT_DIR}/{f}') / 1024
        print(f'  {f}: {size:.1f} KB')

    print(f'\nDisclaimer: {summary["disclaimer"]}')


if __name__ == '__main__':
    main()