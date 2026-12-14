# Thông báo bản quyền của bên thứ ba

Kho mã này chứa một số tệp do người khác viết. Các tệp đó giữ giấy phép và dòng bản quyền của tác giả gốc; giấy
phép MIT của dự án (tệp [LICENSE](LICENSE)) không thay thế chúng. Khi sao chép hoặc phân phối lại dự án, hãy giữ
nguyên tệp này cùng với tệp `LICENSE`.

Thư viện cài qua `requirements.txt` không nằm trong kho mã và không được liệt kê ở đây; xem mục
[Giấy phép](README.md#giấy-phép) của README.

## 1. Bộ giao diện taste-skill

- **Tệp:** mọi tệp trong `src/stroke_advisor/web/static/site/assets/`, trừ các tệp `icons/ui-*.svg` (xem mục 2).
  Hai tệp `src/stroke_advisor/web/static/site/site.css` và `window.css` là của dự án nhưng có dùng lại các lớp và
  biến của bộ này (ghi ở đầu mỗi tệp).
- **Nguồn:** <https://github.com/Leonxlnx/taste-skill>, thư mục `skills/taste-skill/assets/`.
- **Giấy phép:** MIT. Nguyên văn, chép từ tệp `LICENSE` của bản đã tải về:

```text
MIT License

Copyright (c) 2026 Leonxlnx

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Biểu tượng Lucide

- **Tệp:** 15 tệp `src/stroke_advisor/web/static/site/assets/icons/ui-*.svg` (circle-check, clipboard-list, cpu,
  eye, file-spreadsheet, history, key-round, lock, mail-check, server, shield-check, stethoscope, triangle-alert,
  users, webhook).
- **Nguồn:** <https://github.com/lucide-icons/lucide>, lấy qua gói `@iconify-json/lucide` 1.2.100 (theo bảng nguồn
  biểu tượng của bộ taste-skill).
- **Giấy phép:** ISC. Hai biểu tượng `lock` và `server` thuộc nhóm phát triển từ dự án Feather, theo giấy phép MIT
  của Feather. Nguyên văn hai giấy phép, chép từ tệp `LICENSE` của kho Lucide (đọc ngày 14/12/2026):

```text
ISC License

Copyright (c) 2026 Lucide Icons and Contributors

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

```text
The MIT License (MIT) (for the icons listed above)

Copyright (c) 2013-present Cole Bemis

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Trong tệp `LICENSE` của Lucide, đoạn MIT trên đứng sau danh sách các biểu tượng phát triển từ Feather; danh sách đó
có `lock` và `server`.
