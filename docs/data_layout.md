# Dataset layout — Mock_Data và Real_Wanek_Data

Ngày tổ chức lại: 2026-10-17 (Asia/Bangkok).

## 1. Hai nguồn dữ liệu chính

```text
Data/
├── Mock_Data/                                  # 563 file vật lý
│   ├── fabric_synthetic_testset/                # 190 file, giữ nguyên nội dung
│   │   ├── manifest.csv
│   │   ├── generation_summary.json
│   │   ├── README.md
│   │   ├── [4 ảnh contact sheet]
│   │   ├── fabric_A_warp_knit_mesh/
│   │   │   ├── original/
│   │   │   ├── synthetic_good/
│   │   │   ├── synthetic_defect/
│   │   │   └── defect_masks/
│   │   └── fabric_B_brushed_pile_velour_like/
│   │       ├── original/
│   │       ├── synthetic_good/
│   │       ├── synthetic_defect/
│   │       └── defect_masks/
│   └── fabrics/                                # 373 file, giữ nguyên nội dung
│       ├── generation_summary.json
│       ├── fabric_001/
│       │   ├── manifest.csv
│       │   ├── images/
│       │   │   ├── good/                        # lot_001, lot_002, lot_003 cũ
│       │   │   └── defect/                      # 8 legacy defect folders
│       │   └── masks/
│       │       └── defect/                      # 8 folder tương ứng
│       └── fabric_002/
│           ├── manifest.csv
│           ├── images/
│           │   ├── good/
│           │   └── defect/
│           └── masks/
│               └── defect/
├── Real_Wanek_Data/                             # 78 file vật lý
│   ├── fabric_A_warp_knit_mesh/
│   │   └── good/                               # 36 ảnh nguồn
│   ├── fabric_B_brushed_pile_velour_like/
│   │   └── good/                               # 27 ảnh nguồn
│   ├── unclassified/
│   │   └── defect/                             # 14 NG chưa human-verified
│   └── unclassified.zip                        # Archive cũ, không giải nén
├── processed/                                  # Giữ nguyên
│   ├── .gitkeep
│   └── reference_ready/
│       └── .gitkeep
└── raw/                                        # Legacy compatibility / archive
    ├── .gitkeep
    ├── Company.zip                             # Giữ nguyên, chưa phân loại nội dung
    └── Company/
        ├── fabric_synthetic_testset/ → ../../Mock_Data/fabric_synthetic_testset/
        ├── fabrics/ → ../../Mock_Data/fabrics/
        └── real/ → ../../Real_Wanek_Data/
```

Mũi tên biểu diễn đích theo project-relative layout để dễ đọc. Trên máy hiện tại, ba alias được triển khai bằng **Windows NTFS junction có target absolute**; không phải ba bản sao dữ liệu.

## 2. Mapping đã thực hiện

| Trước | Vị trí vật lý hiện tại | File |
|---|---|---:|
| `Data/raw/Company/fabric_synthetic_testset` | `Data/Mock_Data/fabric_synthetic_testset` | 190 |
| `Data/raw/Company/fabrics` | `Data/Mock_Data/fabrics` | 373 |
| `Data/raw/Company/real` | `Data/Real_Wanek_Data` | 78 |
| **Tổng file di chuyển** | | **641** |

Tổng physical inventory dưới `Data/` vẫn **645 file**. Bốn file không thuộc ba cây được di chuyển là `Data/raw/Company.zip` và ba `.gitkeep`. File `Data.zip` ở project root không thuộc scope di chuyển, không giải nén hoặc sửa.

## 3. Không thay đổi ý nghĩa nhãn hoặc bằng chứng

- `Mock_Data` là nhóm nguồn phục vụ mock/demo/research theo yêu cầu, **không có nghĩa mọi file bên trong đều synthetic**. Nó còn chứa `original/` copies và Good crops/biến thể từ ảnh thật.
- Giữ nguyên `origin`, labels, class names, `source_image`/`source_original`, subsets và mask bytes trong các manifest gốc. Không đổi Good crop thành real capture độc lập.
- `Real_Wanek_Data` là tên nguồn, **không chứng nhận nhãn đã human-reviewed**, không xác minh quyền sở hữu/nguồn acquisition ngoài khai báo hiện có.
- 14 NG vẫn chờ review; 63 Good vẫn cần xác nhận defect-free. Không có mask thật mới được tạo.
- Không thay đổi split, threshold, registry, FAISS, model artifacts hoặc historical/postmortem role. Không tái sử dụng dữ liệu cũ thành fresh locked test.
- Hai fabric vẫn INACTIVE, FP16 vẫn REJECTED; training và production acceptance vẫn bị chặn bởi dữ liệu/candidate.

## 4. Vì sao vẫn giữ đường dẫn cũ?

Config hiện hành, registry/reference metadata và các CSV lịch sử có nhiều tham chiếu đến đường dẫn cũ, gồm đường dẫn absolute và nội dung đã pin SHA. Sửa hàng loạt chúng sẽ là migration evidence/artifact rộng hơn việc tổ chức folder.

Vì vậy, dữ liệu vật lý được chuyển sang hai nguồn mới và để junction ở ba vị trí cũ. Code/config/runtime và historical manifest bytes không cần viết lại để tiếp tục đọc được file. Junction không cấp approval hoặc thay đổi trạng thái reference.

Khi đọc/annotate thủ công hoặc viết tooling mới, ưu tiên đường dẫn canonical `Data/Mock_Data` và `Data/Real_Wanek_Data`. Không xóa junction cho đến khi có migration/versioned metadata được review riêng.

Không recurse đồng thời cả đường canonical và aliases để thống kê hoặc backup, vì một số công cụ như Python 3.11 `Path.rglob()` có thể đi qua junction và đếm trùng. Audit đã được sửa để chỉ đi qua physical entries, bỏ qua reparse points/symlinks.

Backup/copy dữ liệu chỉ lấy cây canonical và archive/processed cần thiết, không nhân đôi legacy aliases. Khi đổi vị trí project hoặc sang máy khác, junction absolute cần tạo lại; metadata absolute/historical portability cũng cần migration được review, không mặc định copy là chạy được.

## 5. Kiểm chứng sau di chuyển

- Đối chiếu SHA-256 và byte length cho **645/645 file** theo mapping đường dẫn: không thiếu, không đổi nội dung, không thêm file dữ liệu ngoài dự kiến.
- **641 file** đổi vị trí vật lý; không xóa ảnh, masks hoặc manifest.
- Audit focused tests: **26 passed** (19 unit + 7 integration), gồm inventory không double-count, source roots mới và legacy-path compatibility.
- Governance read-only preflight: `BLOCKED BY DATA / TRAINED CANDIDATE`; hai fabric INACTIVE, metrics null.
- Full regression: **1.946 passed, 1 warning in 215.72 s**; command `scripts/check_phase0_baseline.py --regression --frontend` kết thúc exit 0. Warning FAISS/NumPy private namespace đã có từ trước.
- Frontend TypeScript/Vite build PASS (22 modules); runtime/API/FAISS smoke PASS. Fixtures là synthetic/temp software checks, không phải model-quality evidence.
- **55/55 protected registry/model/reference artifacts** giữ nguyên SHA-256 sau regression.

Chỉ thay đổi code audit để hiểu layout và tránh đếm trùng; không thay production runtime behavior. Các inventory integration assertions được cập nhật từ snapshot 643 file thành **645 file với đúng hai ZIP đã có trước migration**, không xóa file để ép test pass.

## 6. Kiểm tra thủ công

```powershell
Get-ChildItem Data/Mock_Data
Get-ChildItem Data/Real_Wanek_Data
Get-Item Data/raw/Company/fabric_synthetic_testset,Data/raw/Company/fabrics,Data/raw/Company/real |
    Select-Object FullName,LinkType,Target

.\.venv\Scripts\python.exe scripts/audit_training_data.py --summary
.\.venv\Scripts\python.exe scripts/check_phase18_release.py --audit-current
.\.venv\Scripts\python.exe -m pytest tests/test_training_data_audit.py tests/test_training_data_audit_integration.py -q
```

CLI audit thành công không có nghĩa được phép train/activate. Không chạy generator, trainer hoặc activation để kiểm tra layout.
