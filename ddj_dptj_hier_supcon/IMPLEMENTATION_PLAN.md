# DDJ/DPTJ Hierarchical SupCon Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an independent DDJ/DPTJ Pure-Mix experiment using a hierarchical multitask network plus supervised contrastive learning.

**Architecture:** The script reads the matched Pure/Mix dataset, feeds grayscale time-frequency images and 10 handcrafted features into a dual-branch encoder, and trains three heads: DDJ/DPTJ jammer type, Pure/Mix target presence, and final four-class label. A projection head supplies embeddings for supervised contrastive loss so Pure/Mix classes are separated in representation space before final classification.

**Tech Stack:** Python, PyTorch, torchvision ResNet18, pandas, NumPy, matplotlib, PIL.

---

### Task 1: Tests First

**Files:**
- Create: `D:/毕业设计/440/ddj_dptj_hier_supcon/test_hier_supcon.py`

- [x] **Step 1: Write tests for label decomposition, SupCon behavior, and model output shapes.**

- [x] **Step 2: Run the tests and verify they fail because the implementation module does not exist yet.**

### Task 2: Training Script

**Files:**
- Create: `D:/毕业设计/440/ddj_dptj_hier_supcon/hier_supcon_ddj_dptj.py`

- [x] **Step 1: Implement dataset loading and normalization for `Dataset_DDJ_DPTJ_PureMix_Matched`.**

- [x] **Step 2: Implement `HierSupConNet` with image branch, feature branch, jammer head, presence head, class head, and projection head.**

- [x] **Step 3: Implement supervised contrastive loss with robust zero-positive handling.**

- [x] **Step 4: Implement training, evaluation, confusion matrices, learning curve saving, and summary CSV output.**

### Task 3: Verification

**Files:**
- Use: `D:/毕业设计/440/ddj_dptj_hier_supcon/test_hier_supcon.py`
- Use: `D:/毕业设计/440/ddj_dptj_hier_supcon/hier_supcon_ddj_dptj.py`

- [x] **Step 1: Run the unit tests.**

- [x] **Step 2: Run a small smoke training job with a capped sample count and one epoch.**

- [x] **Step 3: Confirm result files are written under `D:/毕业设计/440/ddj_dptj_hier_supcon/smoke_results`.**
