# BgRemover — إزالة خلفية الصور بالزر الأيمن في ويندوز

اضغط بالزر الأيمن على أي صورة ← **إزالة الخلفية** ← تظهر بجانبها نسخة PNG بخلفية شفافة، **بنفس دقة الصورة الأصلية**.
بدون موقع، بدون اشتراك، وبدون رفع صورك لأي مكان: كل المعالجة على جهازك.

**[⬇ تحميل BgRemover.zip](https://github.com/Alidev29/BgRemover/releases/latest/download/BgRemover-portable.zip)**
(ويندوز 10 / 11، 64-بت · حوالي 105 ميجا · النماذج تتحمّل مرة وحدة عند التثبيت، حوالي 1.1 جيجا)

[English summary below](#english) · **[⬇ Download BgRemover.zip](https://github.com/Alidev29/BgRemover/releases/latest/download/BgRemover-portable.zip)**

---

## التحميل

اضغط **[⬇ تحميل BgRemover.zip](https://github.com/Alidev29/BgRemover/releases/latest/download/BgRemover-portable.zip)**
فيتحمّل الملف مباشرة (دائمًا آخر إصدار). أو من صفحة **[الإصدارات (Releases)](../../releases/latest)**.

> ⚠️ لا تحمّل "Source code"، فهذا كود البرنامج وليس البرنامج الجاهز.

## التثبيت

1. فك ضغط الملف في أي مكان (مثلًا التنزيلات).
2. اضغط مرتين على **`BgRemover.cmd`**.
   - إذا ظهر "Windows protected your PC": اضغط **More info** ثم **Run anyway**
     (يظهر لأن البرنامج غير موقّع رقميًا).
3. تفتح نافذة سوداء تعرض كل خطوة: التثبيت، ثم تحميل النماذج **مرة واحدة فقط**
   (حوالي 1.1 جيجا، تحتاج إنترنت) مع النسبة والسرعة والوقت المتبقي.
   النصوص فيها بالإنجليزية، لأن هذه النافذة في ويندوز تعرض العربي مقلوبًا.
4. انتظر حتى تظهر **`All done. Every level is ready.`** ثم أغلق النافذة.
5. تقدر الآن تحذف المجلد الذي فككته. البرنامج مثبّت في `%LOCALAPPDATA%\Programs\BgRemover`.

**لو انقطع الإنترنت أثناء التحميل:** النافذة تكتب السبب وتعيد المحاولة وحدها. ولو فشل التحميل نهائيًا
(تظهر `FAILED`)، اضغط `BgRemover.cmd` مرة ثانية أو اختر "أشخاص / منتجات" من القائمة، فيكمل من حيث توقف.

## الاستخدام

اضغط بالزر الأيمن على صورة (jpg, png, webp, bmp, tif)
← في ويندوز 11: **إظهار المزيد من الخيارات** (أو Shift+F10)
← **إزالة الخلفية** ← اختر المستوى:

| المستوى | متى تستخدمه | الوقت التقريبي* |
|---|---|---|
| **أشخاص / منتجات** | الافتراضي. يحافظ على الشماغ والجاكيت وكل ما يلبسه الشخص | 20–40 ثانية |
| **دقة قصوى (شماغ، شعر، حواف)** | أنظف حواف للشعر وأطراف الشماغ، وتزيل لون الخلفية العالق بها | ضعف الوقت |
| **شعار / QR / ملصق** | خلفية بلون واحد. حواف حادة، بدون ذكاء اصطناعي | أقل من ثانية |
| **سريع** | صور بسيطة | 2–5 ثوانٍ |

\* على لابتوب عادي بدون كرت شاشة.

- النتيجة تُحفظ بجانب الصورة باسم **`الاسم_nobg.png`**، والصورة الأصلية لا تتغير أبدًا.
- تقدر تحدد حتى 15 صورة مرة واحدة من القائمة (حد من ويندوز). لعدد أكبر اسحب الصور وأفلتها على `BgRemover.cmd`.
- تظهر إشعارات عند بدء المعالجة وعند انتهائها.

**عن الـQR:**
- إذا كانت الصورة **QR فقط**، يُحذف الأبيض كله. الـQR الشفاف يُقرأ على الخلفيات **الفاتحة** فقط.
- إذا كان الـQR **جزءًا من تصميم** (ملصق أو منيو)، يبقى الأبيض خلفه حتى يُقرأ على أي خلفية.

## المتطلبات

- ويندوز 10 أو 11 (64 بت).
- ذاكرة 8 جيجا (مستوى "أشخاص / منتجات" يستخدم حتى حوالي 4 جيجا).
- مساحة فاضية حوالي 2.5 جيجا وقت التثبيت، وحوالي 1 جيجا بعده.
- إنترنت **مرة واحدة** وقت التثبيت. بعدها يعمل بدون إنترنت.

## التحديث وإزالة البرنامج

- **التحديث:** حمّل الإصدار الجديد، فك الضغط، واضغط مرتين على `BgRemover.cmd`. لا تحتاج تحذف القديم:
  يستبدله تلقائيًا (ويغلقه لو كان شغّالًا) ويحتفظ بالنماذج المحمّلة.
- **الإزالة:** افتح موجه الأوامر (cmd) في `%LOCALAPPDATA%\Programs\BgRemover` واكتب
  `BgRemover.cmd --uninstall`، ثم احذف المجلد.

## حل المشاكل

- **سجل البرنامج:** `%LOCALAPPDATA%\BgRemover\log.txt` (الصقه في شريط العنوان في مستكشف الملفات).
  آخر الأسطر تقول ما الذي حصل.
- **"النموذج الكبير غير موجود بعد":** التحميل لم يكتمل. البرنامج يفتح نافذة التحميل تلقائيًا ويكمل.
- **الخيار غير ظاهر في القائمة:** في ويندوز 11 هو تحت "إظهار المزيد من الخيارات". أو أعد تشغيل `BgRemover.cmd`.

## الخصوصية

- لا تُرفع أي صورة لأي مكان. كل المعالجة على جهازك.
- الاتصال الوحيد بالإنترنت هو تحميل النماذج مرة واحدة من مصدرها العام، مع التحقق من سلامتها ببصمة SHA-256.

## النماذج والتراخيص

| النموذج | الاستخدام | الترخيص |
|---|---|---|
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (general) | أشخاص / منتجات، دقة قصوى | MIT |
| [IS-Net / DIS](https://github.com/xuebinqin/DIS) (general-use) | سريع | Apache-2.0 |

- الملفات بصيغة ONNX من [rembg](https://github.com/danielgatis/rembg).
- يحوّل البرنامج BiRefNet على جهازك لنسخة تستهلك نصف الذاكرة، بنفس النتيجة (الفرق أقل من 0.002).
- **كلا الترخيصين يسمح بالاستخدام التجاري للصور الناتجة.**

**ترخيص البرنامج نفسه:** [MIT](LICENSE). تقدر تستخدمه وتعدّل عليه وتوزّعه، حتى تجاريًا، بشرط ذكر صاحب الحقوق.

---

<a name="english"></a>
## English

**BgRemover** adds a *Remove background* submenu to the Windows Explorer right-click menu. It writes a
full-resolution transparent `<name>_nobg.png` next to the image. Processing is fully local: images are never uploaded.

- **Download:** **[⬇ Download BgRemover.zip](https://github.com/Alidev29/BgRemover/releases/latest/download/BgRemover-portable.zip)** (Windows 10 / 11, 64-bit · about 105 MB; the models, about 1.1 GB, download once during install).
- **Install:** unzip, double-click `BgRemover.cmd`. A console window shows the install and the one-time model
  download (~1.1 GB) with progress, retries and clear errors. Updating works the same way, over the old version.
- **Levels:**
  - *People / products* (BiRefNet; keeps clothing that extends beyond the body).
  - *Max detail* (adds flip test-time augmentation and edge colour decontamination).
  - *Logo / QR / sticker* (colour keying; QR codes inside a design stay scannable).
  - *Fast* (IS-Net).
- **Requirements:** Windows 10/11 x64, 8 GB RAM, ~2.5 GB free disk during setup, internet once.
- **Models:** BiRefNet (MIT) and IS-Net (Apache-2.0), ONNX exports by rembg. BiRefNet is converted on the PC to
  native `DeformConv` with float16 weights (3.8 GB instead of 7.9 GB RAM, same output).

### For developers

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
python -m pytest -q                       # unit tests (~10 s)
python scripts/fetch_models.py            # models for the real-model tests
python -m pytest -q -m models             # real-model tests (needs ~8 GB RAM)
python scripts/build_portable.py --out dist   # the Windows zip, built from any OS
```

- **Code:** `src/bgremover/`. The entry point is `cli.py`. `pipeline.py` holds the levels, and `modelprep.py` handles model download and conversion.
- **Windows CI:** `.github/workflows/windows.yml` runs the tests and the full user flow on Windows: unzip, install, download, process, and update over a running copy.
- **Releases:** publishing a release runs `.github/workflows/release.yml`, which builds `BgRemover-portable.zip` and attaches it to the release.

### License

[MIT](LICENSE) for this code. The models keep their own licences: BiRefNet is MIT, and IS-Net is Apache-2.0.
