# Coursework Đề tài 11 – Nhóm 4 (LaTeX Report)

Bản báo cáo LaTeX đã được đồng bộ hoàn toàn theo mã nguồn, cấu hình, manifest và kết quả thực nghiệm hiện tại của repository (`src/analysis/coursework_metrics.py`, `experiments/logs/`, `experiments/benchmarks/tables/`, `experiments/eda/tables/`, `experiments/reports/`, `docs/reports/`).

## Nội dung thư mục `report/`
- `report.tex`: tệp điều phối LaTeX chuẩn bài báo/luận văn (`12pt`, `a4paper`, lề `left=3.0cm, right=2.0cm, top=2.5cm, bottom=2.5cm, includeheadfoot`, font đồng nhất `Liberation Serif` + `Liberation Mono`, `\pagenumbering{roman}` cho phần đầu, `\pagenumbering{arabic}` từ Chương 1, `\tableofcontents`, `\listoffigures`, `\listoftables`, `\listofalgorithms`).
- `chapters/`: 13 chương nội dung chuyên sâu (`ch01.tex`--`ch13.tex`) và phụ lục kỹ thuật (`appendix.tex`).
- `media/`: logo UTH (`uth_logo.png`) và 36 hình đồ thị vector PDF / ảnh mẫu JPEG tối ưu (`fig01`--`fig36`) tái tạo tự động từ dữ liệu thật và `source_assets/` qua `scripts/build_report_figures.py`.
- `UTH_CV_Topic11_Group4_Final_Report.pdf`: bản PDF hoàn chỉnh 99 trang (~9,54 MB) sẵn sàng nộp bài, biên dịch 3 lượt bằng XeLaTeX từ `report.tex`.
- `render_report.ipynb`: Notebook hỗ trợ gọi XeLaTeX 3 lượt trong cùng thư mục để xuất `UTH_CV_Topic11_Group4_Final_Report.pdf`.

## Hướng dẫn biên dịch
```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error -jobname=UTH_CV_Topic11_Group4_Final_Report report.tex
xelatex -interaction=nonstopmode -halt-on-error -jobname=UTH_CV_Topic11_Group4_Final_Report report.tex
xelatex -interaction=nonstopmode -halt-on-error -jobname=UTH_CV_Topic11_Group4_Final_Report report.tex
```
Chạy 3 lần liên tiếp để XeLaTeX cập nhật chính xác tham chiếu chéo và số trang cho Mục lục, Danh mục hình và Danh mục bảng.
