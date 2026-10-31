##### Khi crawl dat thì tạo file .env ở root dự án rồi thêm 2 biến có dạng:
```
EMAIL_FACEBOOK = <Email or SDT>
PASSWORD_FACEBOOK = <Password>
```
##### Rồi dùng các lệnh sau để crawl data:
```
cd crawl_data
```
```
python3 main.py
```

##### Chromedriver
Tải ChromeDriver bản Linux x64 khớp với phiên bản Chrome tại https://googlechromelabs.github.io/chrome-for-testing/ rồi giải nén vào `crawl_data/chromedriver-linux64/` (đường dẫn dùng trong `login.py`).
