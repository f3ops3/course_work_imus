import json, os
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
try:
    R = json.load(open(path, encoding="utf-8"))
except UnicodeDecodeError:
    R = json.load(open(path, encoding="cp1251"))

b = R["v_base"]
print("=== Базовий варіант (3 ядра, rho = 0,75) ===")
for k in range(3):
    print(f"Клас {k+1}: W = {b['W'][k]:.3f} ± {b['W_ci'][k]:.3f} с "
          f"(точно {b['W_ex'][k]:.3f}),  Wq = {b['Wq'][k]:.4f} с,  "
          f"переривань = {b['ints'][k]:.3f}")
print(f"Завантаження каналів: {b['util']:.3f}")

print("\n=== Факторний експеримент (ln W(3)) ===")
f = R["factorial"]["W3_log"]
names = ["b0", "b1", "b2", "b3", "b12", "b13", "b23", "b123"]
for n, bj, t, s in zip(names, f["b"], f["t"], f["sig"]):
    print(f"{n:5s} = {bj:+.4f}   t = {t:6.1f}   {'значущий' if s else 'НЕзначущий'}")
print(f"Кохрен G = {f['G']:.3f} (кр. {f['Gcr']:.3f}),  Фішер F = {f['Fp']:.4f} (кр. {f['Fcr']:.2f})")

print("\n=== Варіанти покращення ===")
for name, r in R["impr"].items():
    print(f"{name:26s} W(3) = {r['W'][2]:.2f} с   I(3) = {r['I3']:.2f}   "
          f"Wq(1) = {r['Wq'][0]:.4f} с")