"""
Sinh dữ liệu KTO cho domain pháp luật Việt Nam.

Pipeline 3 bước:
  Bước 1 (select):     Stratified sample 1539 mẫu correct từ SFT data theo loại VB.
  Bước 2 (incorrect):  Gen incorrect cho mỗi correct bằng 3 fallacy techniques
                       (lờ đi tình tiết / thêm tình tiết giả / diễn dịch sai logic).
                       Có checkpoint resume để chạy nhiều phiên.
  Bước 3 (build):      Convert sang format KTO chuẩn HF TRL với label True/False.

Stage:
    python gen_kto_data.py              # chạy cả 3 bước (auto resume bước 2)
    python gen_kto_data.py --stage 1    # chỉ chạy bước 1
    python gen_kto_data.py --stage 2    # chỉ chạy bước 2 (resume)
    python gen_kto_data.py --stage 3    # chỉ chạy bước 3
    python gen_kto_data.py --restart    # xóa checkpoint, gen bước 2 từ đầu

Output:
    kto_correct.json     - mẫu correct sau bước 1
    kto_incorrect.json   - mẫu có correct + incorrect sau bước 2
    kto_failed.json      - mẫu fail validate
    kto_checkpoint.json  - state để resume bước 2
    kto_dataset.json     - data format KTO chuẩn sau bước 3
    kto_dataset_stats.json - thống kê
"""

import json
import os
import sys
import time
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from openai import OpenAI


# config
SFT_INPUT = './sft_output/sft_merge_data.json'
OUTPUT_DIR = './kto_output'

MODEL = 'gpt-5-mini'
REASONING_EFFORT = 'medium'

RANDOM_SEED = 42
MAX_RETRIES = 3
RATE_LIMIT_SLEEP = 0.5

# phân bố target theo loại VB (ratio D:U = 1:1)
TARGET_BY_TYPE = {
    'Nghị định': 500,
    'Luật': 450,
    'Thông tư': 300,
    'Bộ luật': 250,
    'Nghị quyết': 29,
    'Pháp lệnh': 10,
}

# 3 fallacy techniques (chia đều)
FALLACY_TYPES = ['lo_di', 'them_gia', 'dien_dich_sai']

client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])


# helpers
def classify_vb(name):
    """Phân loại loại VB từ source_name."""
    n = name.lower()
    if 'bộ luật' in n:
        return 'Bộ luật'
    if n.startswith('luật') or 'luật ' in n[:30] or 'luật,' in n:
        return 'Luật'
    if 'pháp lệnh' in n:
        return 'Pháp lệnh'
    if 'nghị định' in n:
        return 'Nghị định'
    if 'thông tư' in n:
        return 'Thông tư'
    if 'nghị quyết' in n:
        return 'Nghị quyết'
    if 'quyết định' in n:
        return 'Quyết định'
    return 'Khác'


def safe_save_json(data, path):
    """Atomic write: ghi vào .tmp rồi rename -> không corrupt nếu crash."""
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def safe_load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f'  File không đọc được: {path} - {e}')
        return None


def get_paths():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    return {
        'correct': f'{OUTPUT_DIR}/kto_correct.json',
        'incorrect': f'{OUTPUT_DIR}/kto_incorrect.json',
        'failed': f'{OUTPUT_DIR}/kto_failed.json',
        'checkpoint': f'{OUTPUT_DIR}/kto_checkpoint.json',
        'dataset': f'{OUTPUT_DIR}/kto_dataset.json',
        'stats': f'{OUTPUT_DIR}/kto_dataset_stats.json',
    }


# ============================================================
# BƯỚC 1: STRATIFIED SAMPLE CORRECT
# ============================================================
def stage_select_correct(paths):
    """Stratified sample 1539 mẫu correct theo loại VB."""
    random.seed(RANDOM_SEED)
    total_target = sum(TARGET_BY_TYPE.values())
    
    print(f'\n=== BƯỚC 1: SELECT CORRECT ===\n')
    print(f'Load SFT: {SFT_INPUT}')
    sft = safe_load_json(SFT_INPUT)
    if sft is None:
        print(f'Không tìm thấy {SFT_INPUT}')
        sys.exit(1)
    print(f'  Tổng SFT: {len(sft):,} mẫu')
    
    # group by type
    by_type = defaultdict(list)
    for d in sft:
        t = classify_vb(d['source_name'])
        by_type[t].append(d)
    
    print(f'\nPhân bố SFT theo loại VB:')
    for t, items in sorted(by_type.items(), key=lambda x: -len(x[1])):
        print(f'  {t:<13}: {len(items):>5}')
    
    # stratified sample
    print(f'\nChọn {total_target} mẫu correct:')
    selected = []
    for t, target in TARGET_BY_TYPE.items():
        avail = by_type.get(t, [])
        if len(avail) < target:
            print(f'  {t:<13}: cần {target}, chỉ có {len(avail)} - lấy hết')
            chosen = avail
        else:
            chosen = random.sample(avail, target)
            print(f'  {t:<13}: lấy {target} / {len(avail)}')
        selected.extend(chosen)
    
    # shuffle để khi train không bị grouped by type
    random.shuffle(selected)
    
    safe_save_json(selected, paths['correct'])
    print(f'\nĐã lưu {len(selected)} mẫu: {paths["correct"]}')
    
    # verify
    final_dist = Counter(classify_vb(d['source_name']) for d in selected)
    print(f'\nPhân bố mẫu correct đã chọn:')
    for t, c in sorted(final_dist.items(), key=lambda x: -x[1]):
        print(f'  {t:<13}: {c:>4} ({c*100/len(selected):>4.1f}%)')
    
    vb_count = len(set(d['source_doc'] for d in selected))
    print(f'\nVB unique: {vb_count}')


# ============================================================
# BƯỚC 2: GEN INCORRECT BẰNG 3 FALLACY TECHNIQUES
# ============================================================

FALLACY_DESCRIPTIONS = {
    'lo_di': '''LỜ ĐI TÌNH TIẾT (lo_di):
- Trong "Tiền đề nhỏ", BỎ QUA 1 tình tiết quan trọng có trong câu hỏi
- Tình tiết bị lờ đi phải là DECISIVE (yếu tố quyết định Kết luận đúng)
- "Kết luận" suy ra từ Tiền đề nhỏ thiếu sẽ DẪN ĐẾN PHÁN QUYẾT NGƯỢC LẠI

VÍ DỤ:
  Câu hỏi gốc: "Ông A xây nhà trên đất nông nghiệp, KHÔNG có quyết định
                chuyển mục đích sử dụng đất."
  Tiền đề nhỏ (correct):   "Ông A xây nhà trên đất nông nghiệp; chưa có quyết định
                            chuyển mục đích sử dụng đất."
  Tiền đề nhỏ (incorrect): "Ông A xây nhà trên đất của mình."
                            -> BỎ QUA "đất nông nghiệp + chưa chuyển mục đích"
  Kết luận (incorrect):    "Ông A có quyền sử dụng đất, không vi phạm."
                            -> Sai vì lờ đi yếu tố quyết định''',
    
    'them_gia': '''THÊM TÌNH TIẾT GIẢ (them_gia):
- Trong "Tiền đề nhỏ", THÊM 1 tình tiết KHÔNG có trong câu hỏi gốc
- Tình tiết thêm phải nghe có vẻ hợp lý nhưng KHÔNG có trong tình huống
- "Kết luận" dựa vào tình tiết bịa -> SAI SỰ THẬT

VÍ DỤ:
  Câu hỏi gốc:  "Công ty X chuyển nhượng đất cho Bà B."
  Tiền đề nhỏ (correct):   "Công ty X ký hợp đồng chuyển nhượng đất cho Bà B."
  Tiền đề nhỏ (incorrect): "Công ty X ký hợp đồng chuyển nhượng đất cho Bà B sau khi
                            đã được UBND tỉnh phê duyệt phương án sử dụng đất."
                            -> THÊM "UBND đã phê duyệt" (KHÔNG có trong câu hỏi)
  Kết luận (incorrect):    "Giao dịch hợp lệ, Bà B được cấp Giấy chứng nhận."
                            -> Sai vì dựa vào fact bịa''',
    
    'dien_dich_sai': '''DIỄN DỊCH SAI LOGIC LUẬT (dien_dich_sai):
- Giữ nguyên Tiền đề lớn và Tiền đề nhỏ (không bỏ/thêm fact)
- Nhưng "Kết luận" ÁP DỤNG SAI Điều luật vào tình huống
- Kết luận có thể đảo chủ thể, nhầm hậu quả pháp lý, áp sai trách nhiệm

VÍ DỤ:
  Tiền đề lớn: "Theo Điều 80 NĐ 43/2014, hợp đồng góp vốn chấm dứt khi cá nhân chết."
  Tiền đề nhỏ (correct & incorrect): "Ông A (cá nhân góp vốn) chết."
  Kết luận (correct):   "Hợp đồng chấm dứt; phần đất của Ông A là tài sản thừa kế."
  Kết luận (incorrect): "Công ty X (bên nhận góp vốn) tự động trở thành chủ đất."
                        -> Sai logic: cái chết KHÔNG tự động chuyển quyền sở hữu''',
}


def build_prompt_incorrect(correct_q, correct_a, fallacy_type, doc_name, doc_id, art):
    return f'''Bạn là CHUYÊN GIA PHÁP LUẬT Việt Nam. Cho 1 mẫu CORRECT, hãy sinh mẫu INCORRECT theo fallacy technique được chỉ định.

BỐI CẢNH:
Văn bản: {doc_name} ({doc_id})
Điều: {art}

QUESTION (giữ nguyên):
{correct_q}

CORRECT_ANSWER (gốc):
{correct_a}

NHIỆM VỤ: Sinh INCORRECT_ANSWER theo fallacy:

{FALLACY_DESCRIPTIONS[fallacy_type]}

RÀNG BUỘC BẮT BUỘC:
1. "Tiền đề lớn:" PHẢI GIỮ NGUYÊN 100% - copy y hệt phần "Tiền đề lớn:" của correct_answer.
2. "Tiền đề nhỏ:" và "Kết luận:" PHẢI khác correct ĐÁNG KỂ (không chỉ thêm/bớt từ "không"):
   - Cấm chỉ đảo "vi phạm" <-> "không vi phạm"
   - Cấm chỉ thêm "không" trước động từ
   - Phải có thay đổi NỘI DUNG thực sự theo fallacy đã chọn
3. Format đầy đủ 3 phần (Tiền đề lớn / Tiền đề nhỏ / Kết luận).
4. Toàn bộ <= 1500 ký tự, Kết luận <= 400 ký tự.
5. KHÔNG dùng dấu "..." hoặc "…".
6. Tiền đề nhỏ KHÔNG lẫn nhận xét ("vi phạm", "trái quy định", "bất hợp pháp").
7. Kết luận dứt khoát - KHÔNG dùng "có thể", "tùy thuộc", "tùy theo".

TRẢ VỀ JSON (KHÔNG markdown):
{{
  "incorrect_answer": "Tiền đề lớn: ...\\nTiền đề nhỏ: ...\\nKết luận: ...",
  "fallacy_explanation": "[Giải thích NGẮN cách áp dụng fallacy {fallacy_type}]"
}}'''


def force_tdl_match(correct_a, incorrect_a):
    """Force Tiền đề lớn của incorrect = Tiền đề lớn của correct (post-process safety)."""
    if 'Tiền đề nhỏ:' not in correct_a or 'Tiền đề nhỏ:' not in incorrect_a:
        return incorrect_a, False
    tdl_correct = correct_a.split('Tiền đề nhỏ:')[0]
    rest = incorrect_a.split('Tiền đề nhỏ:', 1)[1]
    return tdl_correct + 'Tiền đề nhỏ:' + rest, True


def validate_incorrect(correct_a, incorrect_a):
    """Validate hard rules cho incorrect answer."""
    for part in ['Tiền đề lớn:', 'Tiền đề nhỏ:', 'Kết luận:']:
        if part not in incorrect_a:
            return False, f"missing_{part.replace(' ', '_').replace(':', '')}"
    
    if len(incorrect_a) > 1700:
        return False, f'too_long ({len(incorrect_a)})'
    if len(incorrect_a) < 200:
        return False, f'too_short ({len(incorrect_a)})'
    
    if '...' in incorrect_a or '…' in incorrect_a:
        return False, 'contains_ellipsis'
    
    try:
        tdn_c = correct_a.split('Tiền đề nhỏ:')[1].split('Kết luận:')[0].strip()
        tdn_i = incorrect_a.split('Tiền đề nhỏ:')[1].split('Kết luận:')[0].strip()
        kl_c = correct_a.split('Kết luận:')[-1].strip().lower()
        kl_i = incorrect_a.split('Kết luận:')[-1].strip().lower()
    except Exception:
        return False, 'parse_failed'
    
    # check không phải trivial negation
    diff_kl = set(kl_c.split()) ^ set(kl_i.split())
    if diff_kl and diff_kl.issubset({'không', 'có', 'và', '.', ',', 'là'}):
        return False, 'trivial_negation'
    
    # check similarity giữa tdn+kl <= 0.90
    text_c = (tdn_c + ' ' + kl_c).lower()
    text_i = (tdn_i + ' ' + kl_i).lower()
    words_c = set(text_c.split())
    words_i = set(text_i.split())
    if not words_c:
        return False, 'empty_correct'
    similarity = len(words_c & words_i) / len(words_c)
    if similarity > 0.90:
        return False, f'too_similar ({similarity:.2f})'
    
    # kết luận không mờ nhạt
    vague_phrases = ['có thể bị', 'có thể phải', 'tùy thuộc', 'tùy theo']
    if any(v in kl_i for v in vague_phrases):
        return False, 'kl_vague'
    
    # tiền đề nhỏ không lẫn nhận xét
    eval_phrases = ['vi phạm', 'trái quy định', 'không phù hợp', 'bất hợp pháp']
    if any(ep in tdn_i.lower() for ep in eval_phrases):
        return False, 'tdn_evaluative'
    
    return True, 'ok'


def gen_one_incorrect(correct_sample, fallacy_type):
    """Gọi API gen 1 incorrect, retry tối đa MAX_RETRIES lần."""
    q = correct_sample['messages'][0]['content']
    a = correct_sample['messages'][1]['content']
    doc_name = correct_sample.get('source_name', '')
    doc_id = correct_sample.get('source_doc', '')
    art = correct_sample.get('article_number', '')
    
    prompt = build_prompt_incorrect(q, a, fallacy_type, doc_name, doc_id, art)
    is_gpt5 = MODEL.startswith('gpt-5')
    
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {
                'model': MODEL,
                'messages': [{'role': 'user', 'content': prompt}],
                'response_format': {'type': 'json_object'},
            }
            if is_gpt5:
                kwargs['reasoning_effort'] = REASONING_EFFORT
            else:
                kwargs['temperature'] = 0.7
            
            resp = client.chat.completions.create(**kwargs)
            result = json.loads(resp.choices[0].message.content)
            incorrect_a = result.get('incorrect_answer', '')
            if not incorrect_a:
                last_err = 'empty_response'
                continue
            
            # force TĐL match correct (post-process safety)
            incorrect_a, forced = force_tdl_match(a, incorrect_a)
            
            ok, reason = validate_incorrect(a, incorrect_a)
            if ok:
                return {
                    'incorrect_answer': incorrect_a,
                    'fallacy_type': fallacy_type,
                    'fallacy_explanation': result.get('fallacy_explanation', ''),
                    'tdl_forced_match': forced,
                }, None
            
            last_err = reason
            time.sleep(0.5)
        
        except Exception as e:
            last_err = f'api_error: {str(e)[:100]}'
            time.sleep(2 ** attempt)
    
    return None, last_err or 'max_retries'


def stage_gen_incorrect(paths, restart=False):
    """Gen incorrect với checkpoint resume."""
    print(f'\n=== BƯỚC 2: GEN INCORRECT ===\n')
    
    # restart: xóa hết
    if restart:
        for key in ['incorrect', 'failed', 'checkpoint']:
            if os.path.exists(paths[key]):
                os.remove(paths[key])
                print(f'Đã xóa: {paths[key]}')
        print()
    
    # load correct
    print(f'Load correct: {paths["correct"]}')
    correct_samples = safe_load_json(paths['correct'])
    if correct_samples is None:
        print(f'Không tìm thấy {paths["correct"]} - chạy bước 1 trước')
        sys.exit(1)
    n_total = len(correct_samples)
    print(f'  Tổng: {n_total:,} mẫu correct')
    
    # load checkpoint + sync
    checkpoint = safe_load_json(paths['checkpoint']) or {
        'completed_indices': [],
        'failed_records': [],
    }
    completed_set = set(checkpoint['completed_indices'])
    
    existing = safe_load_json(paths['incorrect']) or []
    existing_indices = set(e.get('_idx') for e in existing if '_idx' in e)
    if completed_set != existing_indices:
        print(f'Checkpoint không khớp với incorrect file - đồng bộ lại')
        completed_set = existing_indices
        checkpoint['completed_indices'] = sorted(existing_indices)
    
    n_done = len(completed_set)
    if n_done > 0:
        print(f'\nResume: đã có {n_done:,}/{n_total:,}, còn lại {n_total - n_done:,}')
    else:
        print(f'\nStart từ đầu: {n_total:,} mẫu')
    
    incorrect_data = list(existing)
    failed_data = list(checkpoint.get('failed_records', []))
    
    # phân bổ fallacy đều theo idx (deterministic - quan trọng cho resume)
    fallacy_assignments = [FALLACY_TYPES[i % 3] for i in range(n_total)]
    
    print(f'\nPhân bố fallacy: {dict(Counter(fallacy_assignments))}')
    print(f'\nGen với {MODEL}...\n')
    
    n_success = 0
    n_fail = 0
    t0 = time.time()
    
    try:
        for i, correct in enumerate(correct_samples):
            if i in completed_set:
                continue
            
            fallacy = fallacy_assignments[i]
            sd = correct.get('source_doc', '?')
            art = correct.get('article_number', '?')
            
            done = len(completed_set) + n_success + n_fail
            print(f'  [{done+1:>4}/{n_total}] idx={i:<4} {sd:<22} Đ{art:<4} ({fallacy:<15}) ',
                  end='', flush=True)
            
            result, err = gen_one_incorrect(correct, fallacy)
            
            if result:
                entry = {
                    '_idx': i,
                    'messages': correct['messages'],
                    'incorrect_answer': result['incorrect_answer'],
                    'fallacy_type': result['fallacy_type'],
                    'fallacy_explanation': result['fallacy_explanation'],
                    'tdl_forced_match': result['tdl_forced_match'],
                    'source_doc': correct.get('source_doc'),
                    'source_name': correct.get('source_name'),
                    'article_number': correct.get('article_number'),
                    'khoan_number': correct.get('khoan_number'),
                    'source_type': correct.get('source_type'),
                }
                incorrect_data.append(entry)
                checkpoint['completed_indices'].append(i)
                n_success += 1
                print('OK')
            else:
                failed_data.append({
                    'idx': i,
                    'source_doc': sd,
                    'article': art,
                    'fallacy': fallacy,
                    'error': err,
                })
                checkpoint['failed_records'] = failed_data
                n_fail += 1
                print(f'FAIL {err}')
            
            # save sau mỗi mẫu (atomic - an toàn nhất)
            safe_save_json(incorrect_data, paths['incorrect'])
            safe_save_json(failed_data, paths['failed'])
            safe_save_json(checkpoint, paths['checkpoint'])
            
            time.sleep(RATE_LIMIT_SLEEP)
    
    except KeyboardInterrupt:
        print(f'\n\nDừng bởi user (Ctrl+C). Tiến độ đã lưu, chạy lại lệnh để tiếp tục.\n')
        sys.exit(0)
    
    # final save
    safe_save_json(incorrect_data, paths['incorrect'])
    safe_save_json(failed_data, paths['failed'])
    safe_save_json(checkpoint, paths['checkpoint'])
    
    # summary
    elapsed = time.time() - t0
    print(f'\n{"="*60}')
    print(f'Session: OK {n_success:,} / FAIL {n_fail:,}')
    print(f'Tổng đã làm: {len(incorrect_data):,} / {n_total:,}')
    print(f'Thời gian: {elapsed/60:.1f} phút')
    
    if failed_data:
        cnt = Counter(f['error'].split('(')[0].strip() for f in failed_data)
        print(f'\nTop fail reasons:')
        for reason, c in cnt.most_common(5):
            print(f'  {reason:<30}: {c}')


# ============================================================
# BƯỚC 3: BUILD KTO DATASET FORMAT CHUẨN HF TRL
# ============================================================
def stage_build_dataset(paths):
    """Convert incorrect data sang format KTO chuẩn (prompt/completion/label)."""
    print(f'\n=== BƯỚC 3: BUILD DATASET ===\n')
    print(f'Load: {paths["incorrect"]}')
    data = safe_load_json(paths['incorrect'])
    if data is None:
        print(f'Không tìm thấy {paths["incorrect"]} - chạy bước 2 trước')
        sys.exit(1)
    print(f'  Tổng: {len(data):,} cặp')
    
    # build KTO entries (1 cặp -> 2 entries: 1 desirable + 1 undesirable)
    kto_entries = []
    for d in data:
        prompt = d['messages'][0]['content']
        correct_completion = d['messages'][1]['content']
        incorrect_completion = d['incorrect_answer']
        
        meta = {
            'source_doc': d.get('source_doc'),
            'source_name': d.get('source_name'),
            'article_number': d.get('article_number'),
            'khoan_number': d.get('khoan_number'),
            'source_type': d.get('source_type'),
            'fallacy_type': d.get('fallacy_type'),
        }
        
        # desirable (correct)
        kto_entries.append({
            'prompt': prompt,
            'completion': correct_completion,
            'label': True,
            **meta,
        })
        
        # undesirable (incorrect)
        kto_entries.append({
            'prompt': prompt,
            'completion': incorrect_completion,
            'label': False,
            **meta,
        })
    
    safe_save_json(kto_entries, paths['dataset'])
    
    # stats
    n_d = sum(1 for e in kto_entries if e['label'])
    n_u = sum(1 for e in kto_entries if not e['label'])
    
    fallacy_dist = Counter(e['fallacy_type'] for e in kto_entries if not e['label'])
    type_dist = Counter(classify_vb(e['source_name']) for e in kto_entries if e['label'])
    
    avg_prompt = sum(len(e['prompt']) for e in kto_entries) / len(kto_entries)
    avg_d = sum(len(e['completion']) for e in kto_entries if e['label']) / n_d
    avg_u = sum(len(e['completion']) for e in kto_entries if not e['label']) / n_u
    
    stats = {
        'total_entries': len(kto_entries),
        'desirable': n_d,
        'undesirable': n_u,
        'ratio_D_U': f'{n_d}:{n_u}',
        'fallacy_distribution': dict(fallacy_dist),
        'vb_type_distribution': dict(type_dist),
        'avg_prompt_length': round(avg_prompt, 1),
        'avg_correct_length': round(avg_d, 1),
        'avg_incorrect_length': round(avg_u, 1),
    }
    safe_save_json(stats, paths['stats'])
    
    # print
    print(f'\nKTO dataset stats:')
    print(f'  Total entries: {len(kto_entries):,}')
    print(f'  Desirable (True):    {n_d:,}')
    print(f'  Undesirable (False): {n_u:,}')
    print(f'  Tỷ lệ D:U = {n_d}:{n_u}')
    
    print(f'\nPhân bố fallacy:')
    for f, c in fallacy_dist.most_common():
        print(f'  {f:<18}: {c:>4} ({c*100/n_u:.1f}%)')
    
    print(f'\nPhân bố loại VB (desirable):')
    for t, c in type_dist.most_common():
        print(f'  {t:<13}: {c:>4} ({c*100/n_d:>4.1f}%)')
    
    print(f'\nLength stats:')
    print(f'  Avg prompt:    {avg_prompt:.0f} chars')
    print(f'  Avg correct:   {avg_d:.0f} chars')
    print(f'  Avg incorrect: {avg_u:.0f} chars')
    
    print(f'\nĐã lưu:')
    print(f'  {paths["dataset"]}')
    print(f'  {paths["stats"]}')


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Pipeline gen KTO data 3 bước')
    parser.add_argument('--stage', type=int, choices=[1, 2, 3], default=0,
                        help='Chỉ chạy 1 bước cụ thể (mặc định: chạy cả 3)')
    parser.add_argument('--restart', action='store_true',
                        help='Xóa checkpoint bước 2, gen từ đầu')
    args = parser.parse_args()
    
    paths = get_paths()
    
    if args.stage == 1:
        stage_select_correct(paths)
    elif args.stage == 2:
        stage_gen_incorrect(paths, restart=args.restart)
    elif args.stage == 3:
        stage_build_dataset(paths)
    else:
        # chạy cả 3 bước tuần tự
        stage_select_correct(paths)
        stage_gen_incorrect(paths, restart=args.restart)
        stage_build_dataset(paths)
        print(f'\n=== PIPELINE HOÀN TẤT ===')
        print(f'Output cuối: {paths["dataset"]}')


if __name__ == '__main__':
    main()
