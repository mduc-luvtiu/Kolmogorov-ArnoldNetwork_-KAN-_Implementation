# Kolmogorov-Arnold Networks (KAN) vs Multi-Layer Perceptrons (MLP): Phân Tích Thực Nghiệm

Dự án này tập trung vào việc nghiên cứu, triển khai bằng PyTorch và so sánh thực nghiệm một cách toàn diện giữa kiến trúc **Kolmogorov-Arnold Networks (KAN)** (được công bố tại hội nghị **ICLR 2025**) và mô hình **Multi-Layer Perceptrons (MLP)** truyền thống. 

Nghiên cứu tập trung đánh giá các khía cạnh: khả năng biểu diễn toán học, tính trực quan/giải thích được (interpretability), định luật mở rộng quy mô (neural scaling laws), khả năng học liên tục (continual learning), kỹ thuật kéo giãn lưới (grid extension), và hiệu năng tính toán thực tế (inference speed & throughput) trên bộ dữ liệu MNIST.

---

## 📌 Ý Tưởng Cốt Lõi (Core Concept)

Sự khác biệt căn bản giữa hai kiến trúc mạng nơ-ron:

| Kiến trúc | Vị trí hàm kích hoạt (Activation Function) | Tính chất của cạnh (Edges) | Đặc tính |
| :--- | :--- | :--- | :--- |
| **MLP** | Đặt cố định tại các **nodes (neurons)** (ReLU, SiLU, Sigmoid,...) | Chứa các trọng số tuyến tính cố định (weights matrix) | Toàn cục (Global representation), dễ bị quên thảm họa |
| **KAN** | Đặt các hàm kích hoạt học được (learnable) trên các **cạnh (edges)** | Biểu diễn bằng các hàm một biến (univariate B-splines) | Cục bộ (Local support), dễ giải giải, hạn chế quên thảm họa |

### Toán học của KAN Layer
Hàm kích hoạt trên mỗi cạnh $\phi(x)$ trong dự án được triển khai dưới dạng một hàm kích hoạt dư (residual activation function):

$$\phi(x) = w_b \cdot \text{SiLU}(x) + w_s \cdot \text{spline}(x)$$

Trong đó:
- $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$ đóng vai trò là đường kết nối dư cơ bản (residual connection).
- $\text{spline}(x)$ được biểu diễn bằng tổ hợp tuyến tính của các hàm cơ sở **B-splines** trên một lưới điểm (grid points).

Chi tiết phân tích lý thuyết có thể đọc thêm tại [@KAN_analysis.md](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/KAN_analysis.md).

---

## 📂 Cấu Trúc Mã Nguồn & Tệp Tin

Dưới đây là sơ đồ các tệp tin trong dự án:

*   [kan_layer.py](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_layer.py): Triển khai lớp nơ-ron đơn lẻ [KANLayer](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_layer.py#L5-L10). Chứa thuật toán Cox-de Boor tính toán hàm cơ sở B-spline bậc cao và cơ chế cập nhật lưới động [update_grid](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_layer.py#L130-L157) theo phân phối dữ liệu đầu vào.
*   [kan.py](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan.py): Lớp mô hình [KAN](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan.py#L5-L8) hoàn chỉnh, kết nối các lớp [KANLayer](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_layer.py) theo chuỗi tuần tự.
*   [test_kan.py](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/test_kan.py): Chương trình thử nghiệm huấn luyện mô hình KAN trên một hàm 2D đơn giản để kiểm tra tính đúng đắn của logic lan truyền xuôi và lan truyền ngược.
*   [generate_notebook.py](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/generate_notebook.py): Script sinh tự động tệp Jupyter Notebook [KAN_Paper_Analysis.ipynb](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/KAN_Paper_Analysis.ipynb) chứa đầy đủ mã nguồn huấn luyện và trực quan hóa toàn bộ 7 phần thực nghiệm so sánh.
*   [KAN_analysis.md](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/KAN_analysis.md): Tệp phân tích tóm tắt lý thuyết, ưu nhược điểm cốt lõi của Kolmogorov-Arnold Networks.
*   [pyproject.toml](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/pyproject.toml): Định nghĩa cấu hình môi trường phát triển và các thư viện phụ thuộc (`torch`, `numpy`, `matplotlib`, `pypdf`, v.v.).

---

## 📊 Các Thực Nghiệm & Kết Quả Đạt Được

Toàn bộ các thực nghiệm được thiết kế và chạy trực quan trong tệp notebook [KAN_Paper_Analysis.ipynb](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/KAN_Paper_Analysis.ipynb). Các đồ thị kết quả đầu ra bao gồm:

### 1. Xấp xỉ hàm số 2D & Khả năng giải thích (Interpretability)
*   **Mục tiêu**: Xấp xỉ hàm phi tuyến phức tạp: $f(x, y) = \exp(\sin(\pi x) + y^2)$.
*   **So sánh cấu hình**: 
    - KAN cấu hình `[2, 5, 1]` (135 tham số).
    - MLP Shape-matched `[2, 5, 1]` (21 tham số).
    - MLP Parameter-matched `[2, 34, 1]` (137 tham số).
*   **Kết quả**: KAN vượt trội về mặt độ chính xác hội tụ (MSE Loss thấp hơn hẳn) so với cả hai phiên bản MLP.
*   **Tính trực quan**: Đồ thị vẽ các cạnh học được trong mô hình KAN chỉ ra rõ ràng: Nhánh liên kết đầu vào thứ nhất ($x$) tự động học được dạng hình sóng $\sin(\pi x)$, nhánh đầu vào thứ hai ($y$) học được dạng Parabol $y^2$. Mạng KAN không còn là một hộp đen (black-box).

![Đồ thị hội tụ xấp xỉ 2D](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_vs_mlp_2d_convergence.png)
![Đồ thị hàm số học được trên cạnh](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_layer_0_learned_edges.png)

### 2. Định luật tỉ lệ (Neural Scaling Laws)
*   **Mục tiêu**: Đo lường tốc độ suy giảm sai số kiểm nghiệm (Validation MSE) tương ứng với số lượng tham số trên hàm 4D phức tạp.
*   **Kết quả**: Trên biểu đồ Log-Log, đường cong sai số của KAN có độ dốc âm lớn hơn MLP đáng kể. Điều này minh chứng KAN có tốc độ hội tụ và hiệu suất sử dụng tham số vượt trội khi nâng quy mô mô hình (Scaling laws tốt hơn, vượt qua Lời nguyền số chiều).

![Định luật tỉ lệ KAN vs MLP](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_vs_mlp_scaling_laws.png)

### 3. Học liên tục & Hiện tượng quên thảm họa (Continual Learning)
*   **Mục tiêu**: Huấn luyện Phase 1 trên miền $[-1, 0]$ (học hàm $\sin(\pi x)$), sau đó huấn luyện tiếp Phase 2 trên miền $[0, 1]$ (học hàm $\cos(\pi x)$).
*   **Kết quả**: MLP bị **quên thảm họa** hoàn toàn kiến thức của Phase 1 ngay sau khi sang Phase 2. Ngược lại, KAN giữ nguyên chính xác hàm số đã học ở miền bên trái nhờ cơ chế giá đỡ spline cục bộ (local support B-spline).

![Thực nghiệm học liên tục](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_vs_mlp_continual_learning.png)

### 4. Kéo giãn lưới (Grid Extension)
*   **Mục tiêu**: Khởi tạo và huấn luyện nhanh KAN trên lưới thô ($G=3$) sau đó nội suy lưới mịn ($G=15$) bằng phương pháp bình phương tối thiểu ([least squares](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/generate_notebook.py#L577)).
*   **Kết quả**: Sai số sau khi nội suy lưới mịn lập tức được giữ vững mà không thay đổi bản chất hàm số. Sau khi tinh chỉnh thêm vài epoch trên lưới mịn, sai số giảm cực kỳ nhanh chóng. Phương pháp này giúp tiết kiệm lượng lớn tài nguyên so với huấn luyện lưới mịn ngay từ đầu.

### 5. Đánh giá tốc độ tính toán (Speed Benchmark) trên MNIST
*   **Mục tiêu**: Đo độ trễ (Latency - Batch size 1) và băng thông (Throughput - Batch size 1000) trên tập dữ liệu phân loại chữ số viết tay MNIST.
*   **Kết quả**: Đây là hạn chế lớn nhất của KAN ở thời điểm hiện tại. KAN chậm hơn MLP từ **10 đến 50 lần**. Nguyên nhân do việc tính toán đệ quy Cox-de Boor của các spline trên từng cạnh tiêu tốn rất nhiều tài nguyên tính toán phi tuyến tính rời rạc, không thể tối ưu hóa bằng phép nhân ma trận song song ở mức phần cứng giống như MLP.

![Đồ thị benchmark tốc độ](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/kan_vs_mlp_speed_benchmark.png)

---

## 🛠️ Hướng Dẫn Cài Đặt & Sử Dụng

### 1. Yêu cầu môi trường
*   Python 3.10 trở lên
*   Khuyên dùng công cụ quản lý package hiện đại: [uv](https://github.com/astral-sh/uv)

### 2. Cài đặt các thư viện phụ thuộc
Sử dụng `uv` để cài đặt nhanh chóng các thư viện được định nghĩa trong [pyproject.toml](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/pyproject.toml):
```bash
uv pip install -e .
```
Hoặc sử dụng `pip` thông thường:
```bash
pip install -r requirements.txt
```
*(Nếu chưa có file requirements.txt, có thể cài trực tiếp: `pip install torch torchvision numpy matplotlib nbconvert ipykernel pypdf`)*

### 3. Hướng dẫn chạy thử nghiệm
*   **Chạy kiểm tra mô hình KAN cơ bản**:
    ```bash
    python test_kan.py
    ```
    Chương trình sẽ tiến hành huấn luyện KAN `[2, 5, 1]` trong 500 epochs trên tập dữ liệu xấp xỉ 2D và in ra MSE Loss giảm dần qua từng epoch.

*   **Tạo file Jupyter Notebook phân tích chi tiết**:
    ```bash
    python generate_notebook.py
    ```
    Lệnh này sẽ tạo ra file Jupyter Notebook có tên [KAN_Paper_Analysis.ipynb](file:///d:/FPTU/Summer2025_S7/DAT302m/research_paper/KAN_Paper_Analysis.ipynb). Bạn có thể mở file này bằng VS Code hoặc Jupyter Lab/Notebook để chạy trực quan toàn bộ các thực nghiệm và phân tích so sánh chi tiết.

---

## 📝 Kết Luận Tổng Quan

1.  **Ưu điểm**: KAN cung cấp khả năng biểu diễn toán học rất mạnh mẽ, tiết kiệm tham số học tập trên các bài toán khoa học/vật lý, có khả năng giải thích tường minh trực quan đồ thị và hỗ trợ học liên tục xuất sắc chống quên thảm họa.
2.  **Nhược điểm**: Thời gian tính toán chậm hơn nhiều so với MLP truyền thống. Cần có các nghiên cứu cải tiến kiến trúc lưới hoặc phát triển các trình biên dịch tăng tốc nhân tính toán chuyên dụng cho phép toán Spline để KAN có thể thực sự ứng dụng rộng rãi trong các bài toán deep learning quy mô lớn.
