"""
Sinh dữ liệu SFT cho domain pháp luật Việt Nam.

Input: TSV file (1 hoặc nhiều văn bản, format: doc_content\\tmetadata mỗi dòng)
Output: JSON với format messages [{role, content}] + metadata

Pipeline 6 bước:
  1. Parse TSV -> list (doc_content, metadata)
  2. Tách Điều theo regex
  3. Filter SKIP_TITLE_PATTERNS (giải thích từ ngữ, hiệu lực thi hành...)
  4. Tách Khoản nếu Điều quá dài (>8000 chars)
  5. Gọi GPT sinh mẫu (3-layer defense chống "...")
  6. Validate hard rules, save incremental mỗi 10 mẫu
"""

import json
import re
import time
import os
import sys
from pathlib import Path
from collections import Counter
from openai import OpenAI


# config
INPUT_FILE = './data/data_cut.txt'
OUTPUT_DIR = './sft_output'

MODEL = 'gpt-5-mini'
REASONING_EFFORT = 'medium'

MAX_RETRIES = 3
RATE_LIMIT_SLEEP = 0.5
MAX_ARTICLE_CHARS = 8000
MIN_ARTICLE_CHARS = 250
SAVE_EVERY = 10

SPLIT_LONG_ARTICLES_TO_CLAUSES = True
MIN_CLAUSE_CHARS = 200
MAX_CLAUSE_CHARS = 8000

# 15 patterns skip Điều không phù hợp gen tam đoạn luận
# (Điều mở đầu/khung/cuối: định nghĩa, phạm vi, chính sách, hiệu lực, chuyển tiếp...)
SKIP_TITLE_PATTERNS = [
    r'^giải thích từ ngữ',
    r'^phạm vi điều chỉnh',
    r'^đối tượng áp dụng',
    r'^áp dụng pháp luật',
    r'^áp dụng\s+(luật|bộ luật)',
    r'^chính sách\s+(của\s+)?nhà nước',
    r'^nguyên tắc\s+(chung|cơ bản)',
    r'^mục\s*(đích|tiêu)\s+(chung|của)',
    r'^sửa đổi,?\s*bổ sung\s+(một số|các\s+(điều|luật))',
    r'^hiệu lực thi hành',
    r'^quy định chuyển tiếp',
    r'^điều khoản chuyển tiếp',
    r'^điều khoản thi hành',
    r'^trách nhiệm\s+thi hành',
    r'^tổ chức\s+thực hiện\s*$',
]

client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])


# tiếng Việt có dấu (cho regex)
UPPER_VN = (
    r'[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬEÉÈẺẼẸÊẾỀỂỄỆ'
    r'IÍÌỈĨỊOÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢ'
    r'UÚÙỦŨỤƯỨỪỬỮỰYÝỲỶỸỴĐ]'
)
LOWER_VN = (
    r'[a-zđáàảãạăắằẳẵặâấầẩẫậ'
    r'eéèẻẽẹêếềểễệiíìỉĩịoóòỏõọôốồổỗộơớờởỡợ'
    r'uúùủũụưứừửữựyýỳỷỹỵ]'
)


# 1. parse TSV
def parse_documents(path):
    """Parse TSV: mỗi dòng = 1 VB (doc_content\\tmetadata). Trả list (doc_content, meta_dict)."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    lines = text.split('\n')
    # bỏ header nếu có
    if lines and len(lines[0]) < 200 and 'doc_content' in lines[0] and '{' not in lines[0]:
        lines = lines[1:]
    lines = [l for l in lines if l.strip()]
    
    if not lines:
        raise ValueError(f'File {path} rỗng')
    
    documents = []
    for i, line in enumerate(lines, 1):
        parts = line.split('\t')
        if len(parts) < 2:
            print(f'  Dòng {i} thiếu tab, bỏ qua')
            continue
        
        doc_content = parts[0].strip()
        metadata_str = parts[1].strip()
        
        # parse metadata bằng regex (vì có datetime object)
        metadata = {}
        for key in ['DocIdentity', 'DocName', 'OrganName']:
            m = re.search(rf"'{key}'\s*:\s*'([^']*)'", metadata_str)
            if m:
                metadata[key] = m.group(1)
        
        if not metadata.get('DocIdentity'):
            print(f'  Dòng {i} thiếu DocIdentity, bỏ qua')
            continue
        
        documents.append((doc_content, metadata))
    
    return documents


# 2. tách Điều
def extract_articles(doc_content):
    """Tách doc_content thành các Điều dựa vào 'Điều N. <UPPER_VN>'."""
    articles = []
    last_pos = 0
    
    for n in range(1, 500):
        pattern = re.compile(rf'Điều\s+{n}\.\s+({UPPER_VN})', re.UNICODE)
        match = pattern.search(doc_content, last_pos)
        if not match:
            break
        articles.append({'so': n, 'start': match.start()})
        last_pos = match.start() + 1
    
    # fill nội dung
    for i, art in enumerate(articles):
        end = articles[i + 1]['start'] if i + 1 < len(articles) else len(doc_content)
        art['noi_dung'] = doc_content[art['start']:end].strip()
    
    # cắt footer của Điều cuối
    if articles:
        last_text = articles[-1]['noi_dung']
        end_m = re.search(r'(_{3,}|Luật này được Quốc hội)', last_text)
        if end_m:
            articles[-1]['noi_dung'] = last_text[:end_m.start()].strip()
    
    # extract title
    for art in articles:
        head = art['noi_dung'][:300]
        m = re.match(rf"Điều\s+{art['so']}\.\s+(.+?)(?=\s*\d+\s*\.|\s*Trong [Ll]uật|\s*Luật này|$)", head)
        art['tieu_de'] = m.group(1).strip().rstrip('.,;:')[:200] if m else ''
    
    return articles


# 2b. tách Khoản (cho Điều dài, vd NĐ xử phạt giao thông)
def extract_clauses(article_content, article_so):
    """Tách 1 Điều thành các Khoản."""
    body = re.sub(rf'^Điều\s+{article_so}\.\s*', '', article_content)
    
    clauses = []
    last_pos = 0
    for k in range(1, 30):
        if k == 1:
            pattern = re.compile(
                rf'(?:^|(?<={LOWER_VN})|(?<=[.;])){k}\.\s+'
                rf'(Phạt tiền|Ngoài việc|Tịch thu|Tước|Buộc|Áp dụng|{UPPER_VN}{LOWER_VN})',
                re.UNICODE,
            )
        else:
            pattern = re.compile(
                rf'(?<=[.;]){k}\.\s+'
                rf'(Phạt tiền|Ngoài việc|Tịch thu|Tước|Buộc|Áp dụng|{UPPER_VN}{LOWER_VN})',
                re.UNICODE,
            )
        
        m = pattern.search(body, last_pos)
        if not m:
            break
        clauses.append({'k': k, 'start': m.start(), 'first_word': m.group(1)})
        last_pos = m.start() + 1
    
    for i, cl in enumerate(clauses):
        end = clauses[i + 1]['start'] if i + 1 < len(clauses) else len(body)
        cl['noi_dung'] = body[cl['start']:end].strip()
    
    return clauses


# 3. filter Điều
def should_skip(article):
    """Trả về (skip?, reason)."""
    title_lower = article['tieu_de'].lower()
    content_len = len(article['noi_dung'])
    
    if content_len < MIN_ARTICLE_CHARS:
        return True, f'too_short ({content_len} chars)'
    if content_len > MAX_ARTICLE_CHARS:
        return True, f'too_long ({content_len} chars)'
    
    for pat in SKIP_TITLE_PATTERNS:
        if re.match(pat, title_lower):
            return True, f"title_skip ('{pat}')"
    
    return False, 'ok'


# 4. prompt template cho gen từ Điều
PROMPT_ARTICLE = '''Bạn là CHUYÊN GIA PHÁP LUẬT Việt Nam. Dựa CHỈ vào Điều luật dưới đây:

📄 VĂN BẢN: {doc_name}
📋 SỐ HIỆU: {doc_id}
🏛️ CƠ QUAN BAN HÀNH: {organ}
📌 ĐIỀU SỐ: {n}{title_suffix}

NỘI DUNG ĐIỀU:
"""
{content}
"""

NHIỆM VỤ: Sinh 1 mẫu huấn luyện gồm "question" và "correct_answer".

═══════════════════════════════════════
🎯 YÊU CẦU TỔNG QUÁT (BẮT BUỘC TUÂN THỦ)
═══════════════════════════════════════
- Toàn bộ "correct_answer" TỐI ĐA 1500 ký tự (tính cả 3 phần Tiền đề lớn/Tiền đề nhỏ/Kết luận).
- Văn phong PHÁP LÝ, súc tích, KHÔNG lan man, KHÔNG liệt kê dài dòng.
- TUYỆT ĐỐI KHÔNG sao chép nguyên văn dài từ Điều luật. Phải diễn đạt lại.

═══════════════════════════════════════
PHẦN 1: "question" - TÌNH HUỐNG PHÁP LÝ
═══════════════════════════════════════
- Tạo 1 tình huống thực tế có nhân vật cụ thể (Ông A, Công ty X...).
- Có 2-3 tình tiết chính liên quan trực tiếp Điều {n}.
- Độ dài 300-700 chars.
- Kết thúc bằng 1 câu hỏi pháp lý (chọn 1 dạng):
  + "... có vi phạm quy định pháp luật không? Hậu quả pháp lý là gì?"
  + "Hậu quả pháp lý nào sẽ xảy ra đối với ...?"
  + "Quyền và nghĩa vụ của ... là gì?"
  + "Hãy phân tích và áp dụng các quy định pháp luật liên quan."

═══════════════════════════════════════
PHẦN 2: "correct_answer" - TAM ĐOẠN LUẬN
═══════════════════════════════════════
GỒM ĐÚNG 3 PHẦN, nối bằng \\n:

▸ Tiền đề lớn: (≤ 600 chars)
  ★ TỐI ĐA 2 TRÍCH DẪN - chỉ chọn khoản/điểm CỐT LÕI nhất.
  ★ KHÔNG copy nguyên văn - phải DIỄN ĐẠT LẠI ngắn gọn ý chính.
  ★ Format trích dẫn CHÍNH XÁC:
    - "Theo điểm <a/b/c/d/đ> khoản <số> Điều {n} {doc_name}, [diễn giải]"
    - "Theo khoản <số> Điều {n} {doc_name}, [diễn giải]"
    - "Theo Điều {n} {doc_name}, [diễn giải]" (nếu Điều không chia khoản)
  ⚠️ DÙNG "điểm a/b/c/d/đ" - TUYỆT ĐỐI KHÔNG dùng "chữ a/b/c".
  ⚠️ CHỈ trích Điều {n} của {doc_name}. KHÔNG trích Điều khác/Văn bản khác.
  ⚠️ Dùng danh xưng CHUNG ("tổ chức", "cá nhân", "đơn vị điện lực"...).
  ⚠️ CẤM đưa tên nhân vật (Ông A, Công ty X) vào TĐL.
  ⚠️ TUYỆT ĐỐI KHÔNG được dùng dấu "..." (ba chấm) hoặc "…" để rút gọn tên Văn bản.
     Nếu thấy tên VB dài, lần ĐẦU viết đầy đủ "{doc_name}", lần 2+ TRONG CÙNG ANSWER chỉ
     viết NGẮN GỌN: "{doc_id}" hoặc "Nghị định/Luật {doc_id}".
     VÍ DỤ ĐÚNG: "Theo khoản 1 Điều {n} {doc_name}, ... Theo khoản 2 Điều {n} {doc_id}, ..."
     VÍ DỤ SAI: "Theo khoản 1 Điều {n} Nghị định 168/2024/NĐ-CP của Chính phủ quy định xử phạt..."

▸ Tiền đề nhỏ: (≤ 400 chars)
  ★ Liệt kê SỰ KIỆN/HÀNH VI khách quan của nhân vật trong tình huống.
  ★ Viết ngắn, không liệt kê dư thừa.
  ⚠️ KHÔNG dùng từ nhận xét: "vi phạm", "trái quy định", "không phù hợp",
     "bất hợp pháp", "không đúng quy định", "hệ lụy".
  ⚠️ CHỈ liệt kê tình tiết, KHÔNG kết luận sớm.

▸ Kết luận: (≤ 400 chars - BẮT BUỘC NGẮN GỌN)
  ★ Phán quyết DỨT KHOÁT cho nhân vật trong 2-3 câu.
  ★ Nêu rõ: vi phạm/không vi phạm + hậu quả/quyền/nghĩa vụ chính.
  ⚠️ KHÔNG liệt kê thành (1)(2)(3)(4) hay nhiều gạch đầu dòng.
  ⚠️ KHÔNG phân tích từng khoản - chỉ KẾT LUẬN.
  ⚠️ CẤM dùng: "có thể bị", "có thể phải", "có thể gặp", "có thể không", "tùy thuộc", "tùy theo", "nếu... thì...".
  ⚠️ Chọn MỘT danh xưng duy nhất cho nhân vật (vd: "Công ty X").
     KHÔNG dùng dấu gạch chéo (vd KHÔNG viết "Công ty X/nhà máy").

═══════════════════════════════════════
VÍ DỤ ĐÚNG (chỉ tham khảo style, không copy nội dung)
═══════════════════════════════════════
{{
  "question": "Công ty X được cấp giấy phép hoạt động điện lực trong lĩnh vực phát điện. Sau 6 tháng, Công ty X cho Công ty Y mượn giấy phép để Công ty Y vận hành nhà máy điện. Cơ quan kiểm tra phát hiện hành vi này. Công ty X có vi phạm quy định pháp luật không? Hậu quả pháp lý là gì?",
  "correct_answer": "Tiền đề lớn: Theo điểm d khoản 1 Điều 36 Luật Điện lực số 61/2024/QH15, tổ chức bị thu hồi giấy phép hoạt động điện lực nếu cho thuê, cho mượn giấy phép.\\nTiền đề nhỏ: Công ty X cho Công ty Y mượn giấy phép hoạt động điện lực để vận hành nhà máy điện. Hành vi đã được cơ quan kiểm tra phát hiện.\\nKết luận: Công ty X vi phạm điểm d khoản 1 Điều 36 Luật Điện lực số 61/2024/QH15 và bị thu hồi giấy phép hoạt động điện lực. Công ty X chỉ được đề nghị cấp lại sau khi hoàn thành các trách nhiệm, nghĩa vụ theo quy định."
}}

═══════════════════════════════════════
TRẢ VỀ JSON (KHÔNG markdown, KHÔNG giải thích thêm):
═══════════════════════════════════════
{{
  "question": "...",
  "correct_answer": "Tiền đề lớn: ...\\nTiền đề nhỏ: ...\\nKết luận: ..."
}}'''


PROMPT_CLAUSE = '''Bạn là CHUYÊN GIA PHÁP LUẬT Việt Nam. Dựa CHỈ vào Khoản luật dưới đây:

📄 VĂN BẢN: {doc_name}
📋 SỐ HIỆU: {doc_id}
🏛️ CƠ QUAN BAN HÀNH: {organ}
📌 ĐIỀU SỐ: {article_so} - {article_title}
📌 KHOẢN SỐ: {k}

NỘI DUNG KHOẢN:
"""
{content}
"""

NHIỆM VỤ: Sinh 1 mẫu huấn luyện gồm "question" và "correct_answer".

═══════════════════════════════════════
🎯 YÊU CẦU TỔNG QUÁT (BẮT BUỘC TUÂN THỦ)
═══════════════════════════════════════
- Toàn bộ "correct_answer" TỐI ĐA 1500 ký tự (tính cả 3 phần Tiền đề lớn/Tiền đề nhỏ/Kết luận).
- Văn phong PHÁP LÝ, súc tích, KHÔNG lan man, KHÔNG liệt kê dài dòng.
- TUYỆT ĐỐI KHÔNG sao chép nguyên văn dài từ Khoản luật. Phải diễn đạt lại.

═══════════════════════════════════════
PHẦN 1: "question" - TÌNH HUỐNG PHÁP LÝ
═══════════════════════════════════════
- Tạo 1 tình huống thực tế có nhân vật cụ thể (Ông A, Công ty X, Bà B...).
- Tình huống phải có hành vi/sự kiện CỤ THỂ rơi vào MỘT (hoặc nhiều nhất 2) điểm
  trong các điểm a/b/c/d... của Khoản {k} này. KHÔNG bịa hành vi ngoài Khoản.
- Độ dài 300-700 chars.
- Kết thúc bằng 1 câu hỏi pháp lý (chọn 1 dạng):
  + "... có vi phạm quy định pháp luật không? Hậu quả pháp lý là gì?"
  + "Hậu quả pháp lý nào sẽ xảy ra đối với ...?"
  + "Hãy phân tích và áp dụng các quy định pháp luật liên quan."

═══════════════════════════════════════
PHẦN 2: "correct_answer" - TAM ĐOẠN LUẬN
═══════════════════════════════════════
GỒM ĐÚNG 3 PHẦN, nối bằng \\n:

▸ Tiền đề lớn: (≤ 600 chars)
  ★ TỐI ĐA 2 TRÍCH DẪN - chỉ trích điểm/khoản CỐT LÕI nhất.
  ★ KHÔNG copy nguyên văn - phải DIỄN ĐẠT LẠI ngắn gọn.
  ★ Format trích dẫn CHÍNH XÁC:
    - "Theo điểm <a/b/c/d/đ> khoản {k} Điều {article_so} {doc_name}, [diễn giải]"
    - "Theo khoản {k} Điều {article_so} {doc_name}, [diễn giải]" (nếu trích cả khoản)
  ⚠️ DÙNG "điểm a/b/c/d/đ" - TUYỆT ĐỐI KHÔNG dùng "chữ a/b/c".
  ⚠️ CHỈ trích Khoản {k} của Điều {article_so} {doc_name}. KHÔNG trích khoản khác/Điều khác/VB khác.
  ⚠️ Dùng danh xưng CHUNG ("người điều khiển xe", "tổ chức", "cá nhân"...).
  ⚠️ CẤM đưa tên nhân vật (Ông A, Công ty X) vào TĐL.
  ⚠️ TUYỆT ĐỐI KHÔNG được dùng dấu "..." (ba chấm) hoặc "…" để rút gọn tên VB.
     Nếu thấy tên VB dài, lần ĐẦU viết đầy đủ "{doc_name}", lần 2+ TRONG CÙNG ANSWER chỉ
     viết NGẮN GỌN: "{doc_id}" hoặc "Nghị định/Luật {doc_id}".
     VÍ DỤ ĐÚNG: "Theo khoản {k} Điều {article_so} {doc_name}, ... bị xử phạt theo {doc_id}."
     VÍ DỤ SAI: "Theo khoản {k} Điều {article_so} Nghị định 168/2024/NĐ-CP của Chính phủ quy định xử phạt..."

▸ Tiền đề nhỏ: (≤ 400 chars)
  ★ Liệt kê SỰ KIỆN/HÀNH VI khách quan của nhân vật.
  ⚠️ KHÔNG dùng từ nhận xét: "vi phạm", "trái quy định", "không phù hợp",
     "bất hợp pháp", "không đúng quy định".

▸ Kết luận: (≤ 400 chars - BẮT BUỘC NGẮN GỌN)
  ★ Phán quyết DỨT KHOÁT trong 2-3 câu.
  ★ Nêu rõ: vi phạm/không vi phạm + hậu quả CỤ THỂ (mức tiền phạt, trừ điểm GPLX,
    tịch thu, tước GPLX...).
  ⚠️ Nếu Khoản nói mức tiền cụ thể (vd "400.000-600.000 đồng"), KL phải nêu mức này.
  ⚠️ KHÔNG liệt kê thành (1)(2)(3) hay nhiều gạch đầu dòng.
  ⚠️ CẤM dùng: "có thể bị", "có thể phải", "có thể gặp", "có thể không", "tùy thuộc", "tùy theo", "nếu... thì...".
  ⚠️ Chọn MỘT danh xưng duy nhất cho nhân vật. KHÔNG dùng dấu gạch chéo.

═══════════════════════════════════════
TRẢ VỀ JSON (KHÔNG markdown, KHÔNG giải thích thêm):
═══════════════════════════════════════
{{
  "question": "...",
  "correct_answer": "Tiền đề lớn: ...\\nTiền đề nhỏ: ...\\nKết luận: ..."
}}'''


# 5. clean ellipsis (Layer 3 defense)
def clean_ellipsis(answer, doc_name, doc_id):
    """Auto-fix: nếu model cắt cụt tên VB bằng '...' -> replace bằng doc_id ngắn."""
    if '...' not in answer and '…' not in answer:
        return answer
    
    cleaned = answer.replace('…', '...')
    
    if len(doc_name) >= 30:
        prefix = doc_name[:30]
        pattern = re.compile(re.escape(prefix) + r'[^,]*?\.\.\.[^,]*?,\s*', re.IGNORECASE)
        cleaned = pattern.sub(f'{doc_id}, ', cleaned)
    
    cleaned = cleaned.replace('...', '').replace('  ', ' ').strip()
    cleaned = re.sub(r'\s+,', ',', cleaned)
    cleaned = re.sub(r'\s{2,}', ' ', cleaned)
    
    return cleaned


# 6. validate (hard rules)
VAGUE_PATTERNS = [
    r'có thể bị', r'có thể phải', r'có thể sẽ',
    r'có thể gặp', r'có thể không',
    r'có thể đối mặt', r'có thể chịu',
    r'tùy thuộc', r'tùy theo',
    r'\bnếu\s+\w+\s+\w+\s+(thì|sẽ)',
]

EVAL_PHRASES = [
    'vi phạm', 'trái quy định', 'không phù hợp', 'hệ lụy',
    'bất hợp pháp', 'không đúng quy định',
]

CHARACTER_PATTERNS = [
    r'\bÔng [A-ZĐ]', r'\bBà [A-ZĐ]',
    r'\bAnh [A-ZĐ]', r'\bChị [A-ZĐ]',
    r'\bCông ty [A-ZĐ]', r'\bDoanh nghiệp [A-ZĐ]',
]


def validate_sample(result, article_n, expected_khoan=None):
    """Validate strict. Return (pass, reason)."""
    q = result.get('question', '')
    a = result.get('correct_answer', '')
    
    if not q or len(q) < 50:
        return False, 'question_too_short'
    if not a or len(a) < 100:
        return False, 'answer_too_short'
    if len(a) > 1700:
        return False, f'answer_too_long ({len(a)})'
    
    # Layer 2 defense: cấm "..." trong answer
    if '...' in a or '…' in a:
        return False, 'contains_ellipsis'
    
    # đủ 3 phần
    for part in ['Tiền đề lớn:', 'Tiền đề nhỏ:', 'Kết luận:']:
        if part not in a:
            return False, f"missing_{part.replace(' ', '_').replace(':', '')}"
    
    # parse 3 phần
    try:
        tdl = a.split('Tiền đề nhỏ:')[0].replace('Tiền đề lớn:', '').strip()
        tdn = a.split('Tiền đề nhỏ:')[1].split('Kết luận:')[0].strip()
        kl = a.split('Kết luận:')[-1].strip()
    except Exception:
        return False, 'parse_failed'
    
    # TĐL phải nhắc Điều đúng
    if f'Điều {article_n}' not in tdl:
        return False, f'tdl_missing_Điều_{article_n}'
    
    # TĐL phải nhắc khoản đúng (nếu gen từ Khoản)
    if expected_khoan is not None and f'khoản {expected_khoan}' not in tdl.lower():
        return False, f'tdl_missing_khoản_{expected_khoan}'
    
    # TĐL ≤ 2 trích dẫn
    n_citations = len(re.findall(r'\bTheo\s+(?:điểm|khoản|Điều)', tdl))
    if n_citations > 2:
        return False, f'tdl_too_many_citations ({n_citations})'
    
    # KL ≤ 500 chars
    if len(kl) > 500:
        return False, f'kl_too_long ({len(kl)})'
    
    # KL không mờ nhạt
    for vp in VAGUE_PATTERNS:
        if re.search(vp, kl, re.IGNORECASE):
            return False, f'kl_vague({vp})'
    
    # TĐL không có tên nhân vật
    for cp in CHARACTER_PATTERNS:
        if re.search(cp, tdl):
            return False, 'tdl_has_character'
    
    # TĐN không lẫn nhận xét
    for ep in EVAL_PHRASES:
        if ep in tdn.lower():
            return False, f'tdn_evaluative({ep})'
    
    # "chữ a/b" -> phải là "điểm a/b"
    if re.search(r'\bchữ\s+[a-zđ]\)', tdl) or re.search(r'\bchữ\s+[a-zđ]\)', kl):
        return False, 'wrong_citation_format'
    
    # KL không dùng / cho danh xưng (vd "Công ty X/nhà máy")
    if re.search(r'[A-ZĐ]\w*/[a-zđ]', kl):
        return False, 'kl_slash_in_naming'
    
    return True, 'ok'


# 7. gọi API (gen 1 sample)
def gen_one(prompt, article_n, doc_name, doc_id, expected_khoan=None):
    """Gọi GPT, retry tối đa MAX_RETRIES lần."""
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
            
            # Layer 3 defense: auto-fix "..."
            if 'correct_answer' in result:
                result['correct_answer'] = clean_ellipsis(
                    result['correct_answer'], doc_name, doc_id,
                )
            
            ok, reason = validate_sample(result, article_n, expected_khoan)
            if ok:
                return result, None
            
            last_err = reason
            time.sleep(0.5)
        
        except Exception as e:
            last_err = f'api_error: {str(e)[:100]}'
            time.sleep(2 ** attempt)
    
    return None, last_err or 'max_retries'


# 8. xử lý 1 văn bản
def process_document(doc_content, metadata, sft_data, fails, out_file, doc_idx, total_docs):
    """Xử lý 1 VB: tách Điều/Khoản -> gen mẫu -> append vào sft_data + fails."""
    doc_name = metadata.get('DocName', 'Văn bản pháp luật')
    doc_id = metadata.get('DocIdentity', 'unknown')
    organ = metadata.get('OrganName', '')
    
    print(f"\n{'='*60}")
    print(f'VB [{doc_idx}/{total_docs}]: {doc_id}')
    print(f'  {doc_name[:80]}')
    
    articles = extract_articles(doc_content)
    if not articles:
        print('  Không tách được Điều, skip')
        return {'valid': 0, 'gen_ok': 0, 'fail': 0, 'skip': 0}
    
    print(f'  Tách được {len(articles)} Điều ({articles[0]["so"]}-{articles[-1]["so"]})')
    
    # filter + tách khoản
    valid_articles, valid_clauses, skipped = [], [], []
    for art in articles:
        skip, reason = should_skip(art)
        if not skip:
            valid_articles.append(art)
            continue
        
        if 'too_long' in reason and SPLIT_LONG_ARTICLES_TO_CLAUSES:
            clauses = extract_clauses(art['noi_dung'], art['so'])
            kept = 0
            for cl in clauses:
                if MIN_CLAUSE_CHARS <= len(cl['noi_dung']) <= MAX_CLAUSE_CHARS:
                    valid_clauses.append({
                        'article_so': art['so'],
                        'article_title': art['tieu_de'],
                        'k': cl['k'],
                        'noi_dung': cl['noi_dung'],
                    })
                    kept += 1
            skipped.append({'so': art['so'], 'reason': f'{reason} -> split {kept} clauses'})
        else:
            skipped.append({'so': art['so'], 'reason': reason})
    
    n_art = len(valid_articles)
    n_cl = len(valid_clauses)
    total = n_art + n_cl
    print(f'  {n_art} Điều + {n_cl} Khoản = {total} mẫu, {len(skipped)} skip')
    
    if total == 0:
        return {'valid': 0, 'gen_ok': 0, 'fail': 0, 'skip': len(skipped)}
    
    print(f'  Gen {total} mẫu với {MODEL}...')
    gen_ok, gen_fail = 0, 0
    initial_count = len(sft_data)
    
    # gen từ Điều
    for i, art in enumerate(valid_articles):
        n = art['so']
        title_suffix = f" - {art['tieu_de']}" if art['tieu_de'] else ''
        prompt = PROMPT_ARTICLE.format(
            doc_name=doc_name, doc_id=doc_id, organ=organ,
            n=n, title_suffix=title_suffix, content=art['noi_dung'],
        )
        
        print(f'    [{i+1}/{total}] Điều {n} ({len(art["noi_dung"])} chars)... ', end='', flush=True)
        result, err = gen_one(prompt, n, doc_name, doc_id)
        
        if result:
            sft_data.append({
                'messages': [
                    {'role': 'user', 'content': result['question']},
                    {'role': 'assistant', 'content': result['correct_answer']},
                ],
                'source_doc': doc_id,
                'source_name': doc_name,
                'organ_name': organ,
                'article_number': n,
                'article_title': art['tieu_de'],
                'source_type': 'law_article',
            })
            gen_ok += 1
            print('OK')
        else:
            fails.append({'doc_id': doc_id, 'so': n, 'reason': err})
            gen_fail += 1
            print(f'FAIL {err}')
        
        # save incremental mỗi SAVE_EVERY mẫu
        if (len(sft_data) - initial_count) % SAVE_EVERY == 0 and len(sft_data) > initial_count:
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(sft_data, f, ensure_ascii=False, indent=2)
        
        time.sleep(RATE_LIMIT_SLEEP)
    
    # gen từ Khoản
    for j, cl in enumerate(valid_clauses):
        idx = n_art + j
        n, k = cl['article_so'], cl['k']
        prompt = PROMPT_CLAUSE.format(
            doc_name=doc_name, doc_id=doc_id, organ=organ,
            article_so=n, article_title=cl['article_title'], k=k,
            content=cl['noi_dung'],
        )
        
        print(f'    [{idx+1}/{total}] Đ{n}.K{k} ({len(cl["noi_dung"])} chars)... ', end='', flush=True)
        result, err = gen_one(prompt, n, doc_name, doc_id, expected_khoan=k)
        
        if result:
            sft_data.append({
                'messages': [
                    {'role': 'user', 'content': result['question']},
                    {'role': 'assistant', 'content': result['correct_answer']},
                ],
                'source_doc': doc_id,
                'source_name': doc_name,
                'organ_name': organ,
                'article_number': n,
                'article_title': cl['article_title'],
                'khoan_number': k,
                'source_type': 'law_clause',
            })
            gen_ok += 1
            print('OK')
        else:
            fails.append({'doc_id': doc_id, 'so': n, 'khoan': k, 'reason': err})
            gen_fail += 1
            print(f'FAIL {err}')
        
        if (len(sft_data) - initial_count) % SAVE_EVERY == 0 and len(sft_data) > initial_count:
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(sft_data, f, ensure_ascii=False, indent=2)
        
        time.sleep(RATE_LIMIT_SLEEP)
    
    # save sau khi xong VB này
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(sft_data, f, ensure_ascii=False, indent=2)
    
    print(f'  VB {doc_id} xong: {gen_ok}/{total} OK, {gen_fail} fail')
    return {'valid': total, 'gen_ok': gen_ok, 'fail': gen_fail, 'skip': len(skipped)}


# 9. main
def main():
    if not Path(INPUT_FILE).exists():
        print(f'Không thấy file {INPUT_FILE}')
        sys.exit(1)
    
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    print(f'Đọc {INPUT_FILE}')
    documents = parse_documents(INPUT_FILE)
    print(f'Tìm được {len(documents)} VB')
    for i, (_, meta) in enumerate(documents, 1):
        print(f"  {i}. {meta.get('DocIdentity')} - {meta.get('DocName', '')[:70]}")
    
    input_stem = Path(INPUT_FILE).stem
    out_file = f'{OUTPUT_DIR}/sft_{input_stem}.json'
    fail_file = f'{OUTPUT_DIR}/sft_{input_stem}_fails.json'
    print(f'\nOutput: {out_file}')
    
    sft_data, fails = [], []
    stats = []
    
    for i, (doc_content, metadata) in enumerate(documents, 1):
        st = process_document(doc_content, metadata, sft_data, fails, out_file, i, len(documents))
        stats.append({'doc_id': metadata.get('DocIdentity'), **st})
    
    with open(fail_file, 'w', encoding='utf-8') as f:
        json.dump(fails, f, ensure_ascii=False, indent=2)
    
    # summary
    print(f"\n{'='*60}")
    total_valid = sum(s['valid'] for s in stats)
    total_ok = sum(s['gen_ok'] for s in stats)
    total_fail = sum(s['fail'] for s in stats)
    
    print(f'TỔNG KẾT')
    print(f"  {'VB':<22} {'Mẫu':>5} {'OK':>5} {'Fail':>5}")
    for s in stats:
        print(f"  {s['doc_id']:<22} {s['valid']:>5} {s['gen_ok']:>5} {s['fail']:>5}")
    print(f"  {'TỔNG':<22} {total_valid:>5} {total_ok:>5} {total_fail:>5}")
    print(f'\n  Thành công: {total_ok}/{total_valid} ({total_ok*100/max(1, total_valid):.0f}%)')
    print(f"    từ Điều:  {sum(1 for d in sft_data if d.get('source_type') == 'law_article')}")
    print(f"    từ Khoản: {sum(1 for d in sft_data if d.get('source_type') == 'law_clause')}")
    
    if fails:
        print(f'\n  Top fail reasons:')
        cnt = Counter(f['reason'].split('(')[0].strip() for f in fails)
        for reason, c in cnt.most_common(5):
            print(f'    {reason:<30}: {c}')


if __name__ == '__main__':
    main()