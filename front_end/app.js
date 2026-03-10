// // -------------<< get data 30 days >>-------------------
// // Khai báo một biến mảng để "hứng" dữ liệu
// let weatherArray = [];

// // Gọi API để kéo dữ liệu về
// fetch('http://localhost:8000/api/du-bao-30-ngay')
//     .then(response => response.json())
//     .then(result => {
//         // Đưa toàn bộ data vào mảng
//         weatherArray = result.data;

//         // đổ data ra
//         // 1. Xác định vị trí tbody trong DOM
//         const tbody = document.querySelector('.dayList tbody');

//         // 2. Bộ từ điển dịch thứ sang tiếng Việt
//         const dayMap = {
//             "Monday": "Thứ Hai", "Tuesday": "Thứ Ba", "Wednesday": "Thứ Tư",
//             "Thursday": "Thứ Năm", "Friday": "Thứ Sáu", "Saturday": "Thứ Bảy", "Sunday": "Chủ Nhật"
//         };

//         // 3. Hàm render dữ liệu ra bảng
//         function renderTable(dataArray) {
//             let rowsHTML = '';

//             dataArray.forEach((item, index) => {
//                 // Xử lý Ngày: Chuyển "2026-01-05" thành "05/01"
//                 const dateParts = item.Ngay.split('-');
//                 const shortDate = `${dateParts[2]}/${dateParts[1]}`;
                
//                 // Xử lý Thứ: Dịch sang tiếng Việt
//                 const viDay = dayMap[item.Thu] || item.Thu;

//                 // Xử lý Màu sắc Trạng thái
//                 let statusColor = "green";
//                 if (item.Muc_do_rui_ro === "Trung bình") statusColor = "orange";
//                 if (item.Muc_do_rui_ro === "Cao" || item.Muc_do_rui_ro === "Rất cao") statusColor = "red";

//                 // Gắn HTML cho từng dòng
//                 rowsHTML += `
//                     <tr>
//                         <td>(${shortDate}) ${viDay}</td>
//                         <td style="color: ${statusColor}; font-weight: bold;">${item.Muc_do_rui_ro}</td>
//                         <td>${item['precipitation_sum (mm)']} mm</td>
//                         <td>${item['wind_gusts_10m_max (km/h)']} km/h</td>
                        
//                         <td>
//                             <i class="fa-solid fa-circle-info" style="cursor: pointer;" onclick="xemChiTiet(${index})"></i>
//                         </td>
//                     </tr>
//                 `;
//             });

//             // Đổ toàn bộ HTML vào bảng
//             tbody.innerHTML = rowsHTML;
//         }

//         // Gọi hàm để in ra giao diện
//         renderTable(weatherArray);

//         // 4. Hàm chờ sẵn cho tính năng Click xem chi tiết của bạn
//         function xemChiTiet(index) {
//             const dataNgayDo = weatherArray[index];
//             console.log("Bạn vừa bấm xem chi tiết ngày:", dataNgayDo.Ngay);
//             console.log("Toàn bộ data ngày này:", dataNgayDo);
//             // Sau này bạn code cái Modal (Popup) thì nhét logic hiện Modal vào đây nhé!
//         }
//     })
//     .catch(error => console.error("Lỗi gọi API:", error));



