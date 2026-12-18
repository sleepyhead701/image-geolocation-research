# Kết quả job 26051: Linear CE và logit adjustment

Hoàn tất 30 lượt (2 nguồn embedding × 5 cấu hình × 3 seed). Cùng split mới 7.504 ảnh test, 124 đầu ra; Macro-F1 trên 111 nhãn có ảnh test.

| Cấu hình | Top-1 | Top-5 | Macro-F1 | F1 1–19 | F1 20–99 |
|---|---:|---:|---:|---:|---:|
| StreetCLIP + LoRA 672 × 294 + linear LA τ=0,5 (100 epoch) | 86.82% | 97.95% | 63.47% | 41.74% | 58.08% |
| StreetCLIP + LoRA 672 × 294 + linear LA τ=0,25 (100 epoch) | 87.60% | 98.28% | 62.11% | 32.83% | 59.12% |
| StreetCLIP + LoRA 672 × 294 + linear LA τ=0,75 (100 epoch) | 85.03% | 97.50% | 61.18% | 37.25% | 56.72% |
| StreetCLIP frozen 672 × 294 + linear LA τ=0,5 (100 epoch) | 86.03% | 97.65% | 60.77% | 34.74% | 56.54% |
| StreetCLIP + LoRA 672 × 294 + linear CE (100 epoch) | 87.70% | 98.27% | 59.40% | 22.09% | 58.34% |
| StreetCLIP frozen 672 × 294 + linear LA τ=0,75 (100 epoch) | 83.85% | 96.80% | 58.38% | 29.83% | 53.97% |
| StreetCLIP frozen 672 × 294 + linear LA τ=0,25 (100 epoch) | 86.68% | 97.81% | 57.32% | 21.35% | 55.23% |
| StreetCLIP + LoRA 672 × 294 + linear LA τ=1 (100 epoch) | 81.95% | 96.42% | 56.82% | 27.08% | 52.33% |
| StreetCLIP frozen 672 × 294 + linear CE (100 epoch) | 86.82% | 97.94% | 54.93% | 16.63% | 50.81% |
| StreetCLIP frozen 672 × 294 + linear LA τ=1 (100 epoch) | 78.87% | 94.70% | 53.44% | 18.70% | 49.26% |

Validation chọn frozen LA τ=0,5 và LoRA LA τ=0,25. Không thay τ theo cực đại test.

LoRA linear CE đạt Top-1 cao nhất 87,70%. LoRA linear LA τ=0,25 đạt Top-5 cao nhất 98,28%, gần như bằng CE 98,27%. LoRA linear LA τ=0,5 có F1 nhóm 1–19 cao nhất 41,74% ± 4,56 điểm; hơn rerank 0,53 điểm nhưng chỉ 36 ảnh test, chưa chứng minh khác biệt ổn định.

Job 23357 LoRA + rerank vẫn cao nhất về Macro-F1 64,32% và F1 nhóm 20–99 61,33%. Các cực đại thuộc các cấu hình khác nhau.

Frozen linear CE tái lập chính xác đối chứng job 13165 ở cả 3 seed (chênh Top-1 và Macro-F1 bằng 0).

Nguồn HPC: /datastore/binhvp/DinhThienPhuc/runs/streetclip_linear_la_20261113_231849. Dữ liệu gốc tải về cùng thư mục ghi chú này. Bảng đầy đủ 79 nhóm cấu hình và 223 bản ghi: outputs/tong_hop_ket_qua_20261117/Tong_hop_tat_ca_ket_qua_20261117.xlsx.
