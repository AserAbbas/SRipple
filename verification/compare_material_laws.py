"""Generate a matched plane S-wave comparison in the working directory."""
import csv

import matplotlib.pyplot as plt
import numpy as np

import sripple as sr
from sripple.profile import complex_moduli


def main():
    f = np.linspace(5., 60., 221)
    ref = 20.
    rho = 1800.
    base = sr.SeabedProfile.from_arrays([], [200.], [400.], [rho], dp=[.02], ds=[.02])
    curves = {}
    for law in sr.DAMPING_MODELS:
        material = base.convert_damping_model(law, ref)
        mu = np.array([complex_moduli(material.at_frequency(hz).halfspace)[1] for hz in f])
        k = 2*np.pi*f*np.sqrt(rho/mu)
        curves[law] = (-50*mu.imag/mu.real, 2*np.pi*f/k.real, k.imag)
        target = 2*f/ref if law == 'kelvin_voigt' else np.full_like(f, 2.)
        np.testing.assert_allclose(curves[law][0], target, rtol=1e-12)
        np.testing.assert_allclose(mu[f == ref], rho*200**2*(1-.04j), rtol=1e-12)
    with open("damping_models.csv", "w", newline="", encoding="utf-8") as out:
        table = csv.writer(out)
        table.writerow(["model", "frequency_hz", "Ds_percent", "phase_speed_m_s", "alpha_Np_m"])
        for law, values in curves.items():
            table.writerows((law, *row) for row in zip(f, *values))
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.25))
    fig.subplots_adjust(left=.066, right=.988, bottom=.28, top=.76, wspace=.32)
    styles = {"hysteretic": ("Hysteretic", "#245593", "-", 3.1),
              "kjartansson": ("Kjartansson", "#be4909", (0, (4, 3)), 1.9),
              "kelvin_voigt": ("Kelvin–Voigt", "#007968", "-", 2.2)}
    fig.suptitle("Shear waves in one solid, matched at 20 Hz", fontsize=16, weight="bold", y=.975)
    titles = ["Material damping (%)", "Phase speed (m/s)", "Attenuation (Np/m)"]
    for i, ax in enumerate(axes):
        ax.set_title(titles[i], pad=10, fontsize=12)
        ax.axvline(ref, color="#788695", lw=1.3, ls=":")
        for law, (label, color, style, width) in styles.items():
            ax.plot(f, curves[law][i], lw=width, ls=style, c=color, label=label)
        ax.set(xlim=(5,60), xticks=[5, 20, 40, 60], xlabel="Frequency (Hz)")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", color="#dfe4ec", lw=.7)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 6.35)
    axes[2].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5,.084), frameon=False, ncol=3, fontsize=11)
    fig.text(.5,.035,"Hysteretic and Kjartansson damping coincide at 2%. Their attenuation curves nearly overlap.",
             ha="center", fontsize=10)
    fig.savefig("damping_models.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
