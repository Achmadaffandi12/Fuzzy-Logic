import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# 1. Mendefinisikan variabel fuzzy

kelembapan = ctrl.Antecedent(np.arange(0, 101, 1), 'kelembapan')
cahaya     = ctrl.Antecedent(np.arange(0, 1001, 1), 'cahaya')
air        = ctrl.Consequent(np.arange(0, 11, 1), 'air')

# 2. Membuat membership function

# Kelembapan
kelembapan['kering'] = fuzz.trapmf(kelembapan.universe, [0, 0, 20, 40])
kelembapan['normal'] = fuzz.trimf(kelembapan.universe, [30, 50, 70])
kelembapan['basah']  = fuzz.trapmf(kelembapan.universe, [60, 80, 100, 100])

# Cahaya
cahaya['rendah'] = fuzz.trapmf(cahaya.universe, [0, 0, 200, 400])
cahaya['sedang'] = fuzz.trimf(cahaya.universe, [300, 500, 700])
cahaya['tinggi'] = fuzz.trapmf(cahaya.universe, [600, 800, 1000, 1000])

# Air
air['sedikit'] = fuzz.trapmf(air.universe, [0, 0, 2, 4])
air['sedang']  = fuzz.trimf(air.universe, [3, 5, 7])
air['banyak']  = fuzz.trapmf(air.universe, [6, 8, 10, 10])


# 3. Mendefinisikan aturan (rules)

rule1 = ctrl.Rule(kelembapan['kering'] & cahaya['tinggi'], air['banyak'])
rule2 = ctrl.Rule(kelembapan['kering'] & cahaya['sedang'], air['sedang'])
rule3 = ctrl.Rule(kelembapan['kering'] & cahaya['rendah'], air['sedang'])
rule4 = ctrl.Rule(kelembapan['normal'] & cahaya['tinggi'], air['sedang'])
rule5 = ctrl.Rule(kelembapan['normal'] & cahaya['sedang'], air['sedang'])
rule6 = ctrl.Rule(kelembapan['normal'] & cahaya['rendah'], air['sedikit'])
rule7 = ctrl.Rule(kelembapan['basah'] & cahaya['tinggi'], air['sedikit'])
rule8 = ctrl.Rule(kelembapan['basah'] & cahaya['sedang'], air['sedikit'])
rule9 = ctrl.Rule(kelembapan['basah'] & cahaya['rendah'], air['sedikit'])


# 4. Membuat sistem kontrol

sistem_penyiraman_ctrl = ctrl.ControlSystem([
    rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9
])
sistem_penyiraman = ctrl.ControlSystemSimulation(sistem_penyiraman_ctrl)


# 5. Menguji beberapa input

test_data = [
    (10, 900),   # sangat kering & cahaya tinggi
    (35, 750),   # contoh yang kita bahas
    (50, 300),   # normal & cahaya sedang
    (80, 100),   # basah & cahaya rendah
    (20, 150)    # kering & rendah
]

for kelembapan_val, cahaya_val in test_data:
    sistem_penyiraman.input['kelembapan'] = kelembapan_val
    sistem_penyiraman.input['cahaya'] = cahaya_val
    sistem_penyiraman.compute()
    print(f"Kelembapan={kelembapan_val}%, Cahaya={cahaya_val} lux -> Air={sistem_penyiraman.output['air']:.2f} L")


# 6. Memvisualisasikan dalam 1 figure

fig, axs = plt.subplots(3, 1, figsize=(8, 10))

# Plot kelembapan
axs[0].plot(kelembapan.universe, fuzz.trapmf(kelembapan.universe, [0, 0, 20, 40]), 'r', linewidth=1.5, label='Kering')
axs[0].plot(kelembapan.universe, fuzz.trimf(kelembapan.universe, [30, 50, 70]), 'g', linewidth=1.5, label='Normal')
axs[0].plot(kelembapan.universe, fuzz.trapmf(kelembapan.universe, [60, 80, 100, 100]), 'b', linewidth=1.5, label='Basah')
axs[0].set_title('Kelembapan Tanah')
axs[0].legend()

# Plot cahaya
axs[1].plot(cahaya.universe, fuzz.trapmf(cahaya.universe, [0, 0, 200, 400]), 'r', linewidth=1.5, label='Rendah')
axs[1].plot(cahaya.universe, fuzz.trimf(cahaya.universe, [300, 500, 700]), 'g', linewidth=1.5, label='Sedang')
axs[1].plot(cahaya.universe, fuzz.trapmf(cahaya.universe, [600, 800, 1000, 1000]), 'b', linewidth=1.5, label='Tinggi')
axs[1].set_title('Cahaya Matahari')
axs[1].legend()

# Plot air
axs[2].plot(air.universe, fuzz.trapmf(air.universe, [0, 0, 2, 4]), 'r', linewidth=1.5, label='Sedikit')
axs[2].plot(air.universe, fuzz.trimf(air.universe, [3, 5, 7]), 'g', linewidth=1.5, label='Sedang')
axs[2].plot(air.universe, fuzz.trapmf(air.universe, [6, 8, 10, 10]), 'b', linewidth=1.5, label='Banyak')
axs[2].set_title('Jumlah Air')
axs[2].legend()

plt.tight_layout()
plt.show()