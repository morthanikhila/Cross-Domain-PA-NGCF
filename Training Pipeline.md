# Training Pipeline for Cross-Domain PA-NGCF


1. Load dataset from both domains.
2. Build G_A and G_B.
3. Merge into unified graph G_total.
4. Select anchors across entire graph.
5. Compute position vectors.
6. Initialize embeddings (shared users, separate items).
7. Perform PA-GCN propagation in unified graph.
8. Apply layer-weighting (softmax).
9. Compute predictions:
     - In domain A
     - In domain B
10. Compute L_total = L_A + L_B + λ*L_align.
11. Backprop.
12. Update:
     - embeddings
     - GCN weights
     - anchor parameters
     - layer weights
13. Evaluate on domain-specific test sets.
