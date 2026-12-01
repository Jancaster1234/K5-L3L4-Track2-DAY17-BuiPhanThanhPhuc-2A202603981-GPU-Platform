# BONUS · Gloo all-reduce và Ray

## Gloo all-reduce

Ping-pong giữa hai process đo được băng thông **1,04 GB/s**. Với ring, thời gian lý tưởng được ước tính bằng `T = 2(N−1)/N × S/B`; số đo thực tế chậm hơn công thức 1,4–1,7× ở N=2 và 2,0–2,1× ở N=4, với S từ 16 đến 64 MiB.

Công thức chỉ tính lượng dữ liệu phải truyền theo băng thông B. Nó chưa tính phép cộng các phần tử tại mỗi process, độ trễ khởi động cho từng bước truyền, và cũng giả định thuật toán ring; Gloo không nhất thiết chọn đúng ring trong mọi trường hợp. Vì vậy đây là mốc lý tưởng để so sánh, không phải dự báo chính xác thời gian chạy.

Chênh lệch tăng khi N lên 4 vì các process cùng một laptop tranh băng thông bộ nhớ và loopback. Đo ping-pong giữa hai process không thể hiện đầy đủ tranh chấp khi nhiều process cùng truyền và cộng dữ liệu. Trên cụm nhiều máy, mỗi máy có card mạng riêng nên mức tranh chấp loopback khác, dù vẫn còn chi phí giao tiếp và đồng bộ.

## Ray so với multiprocessing

Cả hai cách đều xử lý đúng **6.000/6.000 kiện**, không mất, không trùng và imbalance **1,02**. Khi worker Ray đã chạy sẵn, shard mất **0,95 s**; multiprocessing dùng `spawn` lại mỗi lần mất **4,80 s**. Ray có ít dòng logic hơn (22 so với 30), và `ray.put` cho phép đưa dữ liệu vào object store để các worker dùng chung thay vì gửi lại nhiều bản sao.

Điểm cần tính vào là `ray.init` mất **14,2 s**. Nếu chỉ chạy một lượt, tổng thời gian khởi tạo và xử lý của Ray khoảng 15,11 s, lâu hơn multiprocessing 4,80 s. Giải bất đẳng thức `14,16 + 0,95k < 4,80k` cho thấy Ray bắt đầu lợi hơn từ khoảng lượt thứ 4 (k nguyên). Vì vậy Ray hợp khi cluster đã sống hoặc có nhiều đợt việc liên tiếp; với job ngắn chạy một lần rồi thoát, multiprocessing đơn giản và nhanh hơn theo số đo này.

