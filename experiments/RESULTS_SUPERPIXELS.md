# GrabCut Superpixel Comparison (Option 1 — scikit-image)

- **Dataset:** GrabCut (`50` images, lasso scribbles)
- **EGSIS LCU:** `V6b` defaults (`cielab_grad`, `adaptive_rbf`, `border_contrast`, `balanced_budget`, `boundary_attenuation=1.0`, `lcu_max_iter=100`)

## Summary Table (Accuracy, Oracle Ceiling & Runtime)

| ID | Method | Avg SPs | Oracle IoU | Oracle B3-ERR | EGSIS IoU | EGSIS F1 | Global ERR | B3-ERR (3px) | B3-IoU | SP ms | Graph+LCU ms | Total ms |
|----|--------|---------|------------|---------------|-----------|----------|------------|--------------|--------|-------|--------------|----------|
| SP-SLIC | SLIC (n=600, padrão) | 576 | 0.9437 | 23.38% | **0.9167** | 0.9556 | 1.52% | **26.89%** | 0.5371 | 638 | 709 | 1347 |
| SP-SLICO | SLICO (n=600) | 596 | 0.9406 | 24.48% | **0.9152** | 0.9549 | 1.58% | **27.60%** | 0.5332 | 700 | 652 | 1352 |
| SP-WS-1 | Compact Watershed (c=1e-3) | 599 | 0.9362 | 23.73% | **0.9144** | 0.9542 | 1.54% | **27.11%** | 0.5325 | 361 | 620 | 982 |
| SP-WS-2 | Compact Watershed (c=5e-4) | 599 | 0.9333 | 23.55% | **0.9135** | 0.9538 | 1.58% | **26.95%** | 0.5372 | 388 | 662 | 1050 |
| SP-FH-1 | Felzenszwalb (s=100, m=50) | 384 | 0.9329 | 22.52% | **0.9039** | 0.9481 | 1.85% | **28.32%** | 0.5175 | 497 | 567 | 1064 |
| SP-FH-2 | Felzenszwalb (s=60, m=30) | 780 | 0.9521 | 19.95% | **0.9176** | 0.9561 | 1.53% | **27.59%** | 0.5256 | 539 | 888 | 1427 |
