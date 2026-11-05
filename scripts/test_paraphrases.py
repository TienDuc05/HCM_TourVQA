import io
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        if isinstance(_stream, io.TextIOWrapper):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hcm_tourvqa.fast_qa_engine import LANDMARK_BY_NAME, answer_known_fast

TESTS=[
("Dinh Độc Lập","Người thiết kế công trình này là ai?","Ngô Viết Thụ"),
("Dinh Độc Lập","Nơi này thuộc quận mấy?","Quận 1"),
("Dinh Độc Lập","Công trình này gắn với sự kiện lịch sử nào?","30/4/1975"),
("Nhà thờ Đức Bà Sài Gòn","Nhà thờ này xây lúc nào?","1877"),
("Nhà thờ Đức Bà Sài Gòn","Kiến trúc của nhà thờ theo phong cách gì?","Roman"),
("Chợ Bến Thành","Chợ này ở quận nào?","Quận 1"),
("Chợ Bến Thành","Cổng có tháp đồng hồ gọi là gì?","Cổng Nam"),
("Landmark 81","Tòa nhà này cao bao nhiêu?","461,2"),
("Landmark 81","Có mấy tầng?","81 tầng"),
("Landmark 81","Nằm trong khu đô thị nào?","Vinhomes Central Park"),
("Bitexco Financial Tower","Tòa nhà này được lấy cảm hứng từ gì?","Búp sen"),
("Bitexco Financial Tower","Đài quan sát tên gì?","Saigon Skydeck"),
("Bến Nhà Rồng","Nằm cạnh con sông nào?","Sông Sài Gòn"),
("Chùa Ngọc Hoàng","Chùa này thờ ai?","Ngọc Hoàng"),
("Chùa Bà Thiên Hậu","Vị thần này bảo hộ cho những ai?","Người đi biển"),
]
ok=0
for landmark,q,needle in TESTS:
    r=answer_known_fast(LANDMARK_BY_NAME[landmark],q)
    hit=needle.lower() in r["answer"].lower()
    ok+=hit
    print(("OK" if hit else "FAIL"),"|",landmark,"|",q,"=>",r["answer"],"| intent",r["intent"])
print(f"\\nPassed {ok}/{len(TESTS)}")
raise SystemExit(0 if ok == len(TESTS) else 1)

