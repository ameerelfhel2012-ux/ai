# استيراد كائنات Mesh وPlotter من مكتبة vedo:
# - Mesh: بيستخدم لتحميل أو إنشاء مجسم ثلاثي الأبعاد.
# - Plotter: بيستخدم لإنشاء نافذة عرض تحتوي على المشهد ثلاثي الأبعاد.
from vedo import Mesh, Plotter

# استيراد مكتبة OpenCV: عشان نقدر نقرأ الكاميرا، ونعرض الفيديو ونعمل عليه معالجة.
import cv2

# استيراد مكتبة MediaPipe: مكتبة من جوجل فيها نماذج جاهزة للتعرف على حركات الجسم واليد.
import mediapipe

# استيراد مكتبة numpy: مكتبة قوية للعمليات الرياضية واللوغاريتمات.
import numpy

# =====================================================================================================================

# تحميل مجسم ثلاثي الأبعاد من ملف "tinker.obj" وتحويله لكائن Mesh:
# بعد كده بنعدل عليه:
# - نخلي لونه أبيض.
# - نصغره بنسبة 8%.
# - نخليه شفاف بنسبة 50%.
# (فيه جزء متروك للتجربة: .wireframe().linewidth(0.5) لو حبيت تظهر المجسم كشبكة)
mesh = Mesh("tinker.obj").color('white').scale(0.08).alpha(0.5)

# نحرك المجسم عشان يتوسط المشهد:
# بنطرح متوسط مواقع كل النقاط (vertices) من كل نقطة.
# الهدف: جعل مركز المجسم هو نقطة الأصل (0,0,0).
mesh.points -= mesh.points.mean(axis=0)

# إنشاء نافذة عرض باستخدام Plotter:
# - bg='black' → الخلفية سودة.
# - interactive=False → مش هنسمح بتحكم مباشر بالماوس.
# - size=(1920, 1100) → حجم النافذة بالبكسل.
# - pos=(0, 0) → موقع النافذة على الشاشة.
vp = Plotter(bg='black', interactive=False, size=(1920, 1100), pos=(0, 0))

# عرض المجسم في نافذة العرض:
# - axes=0 → إخفاء المحاور.
# - viewup="z" → اتجاه النظر لأعلى هو المحور Z.
# - camera={'pos': (0, -50, 0), 'viewup': (0, 0, 1)} → تحديد موقع واتجاه الكاميرا.
# - resetcam=True → يعيد ضبط الكاميرا حسب المشهد.
vp.show(mesh, axes=0, viewup="z", camera={'pos': (0, -50, 0), 'viewup': (0, 0, 1)}, resetcam=True)

# تحميل نموذج تتبع اليدين من مكتبة mediapipe.
mediapipe_hands = mediapipe.solutions.hands

# تهيئة كائن تتبع اليد:
# - max_num_hands=2 → أقصى عدد من الأيادي اللي ممكن يتتبعهم هو 2.
# - min_detection_confidence=0.8 → أقل ثقة مطلوبة لاكتشاف اليد.
# - min_tracking_confidence=0.8 → أقل ثقة مطلوبة للاستمرار في تتبع اليد.
hands = mediapipe_hands.Hands(max_num_hands=2, min_detection_confidence=0.8, min_tracking_confidence=0.8)

# فتح الكاميرا باستخدام OpenCV:
# - 0 معناها الكاميرا الأساسية المتصلة بالجهاز.
cap = cv2.VideoCapture(0)


# تعريف دالة لحساب الزاوية (بالدرجات) بين نقطتين على المستوى XY:
# بنستخدم arctan2 عشان نحصل على الزاوية بين متجهين.
def calc_angle(p1, p2):
    return numpy.degrees(numpy.arctan2(p2.y - p1.y, p2.x - p1.x))


# تعريف دالة لحساب المسافة الإقليدية بين نقطتين في الفراغ (X, Y, Z):
# قانون فيثاغورس الثلاثي الأبعاد.
def calc_distance(p1, p2):
    return ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2) ** 0.5


# تعريف متغيرات لتخزين القيم السابقة لحركات اليد اليمين والشمال:
# - زاوية اليد اليمين.
# - المسافة بين المعصم والسبابة في اليد اليمين.
# - زاوية اليد الشمال.
# - scale: مقياس حجم المجسم.
prev_angle_right = None
prev_distance_right = None
prev_angle_left = None
scale = 1.0

# بدء حلقة لا نهائية عشان نقرأ كل فريم من الكاميرا ونتعامل معاه.
while True:
    # قراءة صورة جديدة من الكاميرا.
    success, frame = cap.read()

    # لو مفيش صورة (مثلاً الكاميرا اتقفلت)، نخرج من الحلقة.
    if not success:
        break

    # نعكس الصورة أفقياً (mirror) عشان تبقى زي المراية (تطابق حركة المستخدم).
    frame = cv2.flip(frame, 1)

    # نحول الصورة من BGR إلى RGB لأن mediapipe بتتعامل مع RGB فقط.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # نعالج الصورة باستخدام كائن hands عشان نحصل على نتائج تتبع اليد.
    results = hands.process(rgb)

    # لو تم اكتشاف يد أو أكتر:
    if results.multi_hand_landmarks and results.multi_handedness:
        # نعدي على كل يد تم اكتشافها:
        for i in range(len(results.multi_hand_landmarks)):
            # lm: معالم اليد (مواقع النقاط).
            lm = results.multi_hand_landmarks[i]

            # label: نوع اليد (Right أو Left).
            label = results.multi_handedness[i].classification[0].label

            # نقاط مهمة من اليد:
            wrist = lm.landmark[0]  # المعصم.
            pinky = lm.landmark[17]  # الخنصر.
            index = lm.landmark[8]  # السبابة.

            # لو اليد يمين:
            if label == "Right":
                # نحسب الزاوية بين المعصم والخنصر (لتحديد دوران المجسم حول Y).
                angle = calc_angle(wrist, pinky)

                # لو فيه زاوية سابقة محفوظة:
                if prev_angle_right is not None:
                    # نلف المجسم حول المحور Y بفرق الزاويتين.
                    mesh.rotate(angle - prev_angle_right, axis=[0, 1, 0])

                # نخزن الزاوية دي عشان نستخدمها في الفريم اللي بعده.
                prev_angle_right = angle

                # نحسب المسافة بين المعصم والسبابة (لتحديد عملية التكبير/التصغير).
                dist = calc_distance(wrist, index)

                # لو فيه مسافة سابقة:
                if prev_distance_right is not None:
                    # فرق المسافة عن الفريم السابق.
                    delta = dist - prev_distance_right

                    # نحدث قيمة الـ scale (بحيث تكون بين 0.1 و 3.0).
                    scale = max(0.1, min(scale + delta * 5, 3.0))

                    # نعدل حجم المجسم بفرق النسبة.
                    mesh.scale(1 + delta * 5)

                # نخزن المسافة الحالية.
                prev_distance_right = dist

            # لو اليد شمال:
            elif label == "Left":
                # نحسب الزاوية بين المعصم والسبابة (لتحديد دوران حول X).
                angle_x = calc_angle(wrist, index)

                # لو فيه زاوية سابقة محفوظة:
                if prev_angle_left is not None:
                    # نلف المجسم حول المحور X.
                    mesh.rotate(angle_x - prev_angle_left, axis=[1, 0, 0])

                # نخزن الزاوية الحالية.
                prev_angle_left = angle_x

    else:
        # لو مفيش يد ظاهرة، نصفر القيم السابقة عشان نبدأ من جديد.
        prev_angle_right = prev_distance_right = prev_angle_left = None

    # نعمل تحديث للعرض في نافذة vedo.
    vp.render()

    # لو المستخدم ضغط على مفتاح Esc (كود المفتاح = 27)، نخرج من الحلقة.
    if cv2.waitKey(1) & 0xFF == 27:
        break

# بعد الخروج من الحلقة: نقفل الكاميرا.
cap.release()

# نقفل كل نوافذ OpenCV اللي اتفتحت.
cv2.destroyAllWindows()

# نسمح بالتحكم التفاعلي في نافذة vedo بعد انتهاء المعالجة.
vp.interactive().close()
