import math
from matplotlib.patches import Circle
import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo
import streamlit as st
import os
import matplotlib.pyplot as plt

#----- Gráfico del Modelo 3D NH3 -----
def dibujar_nh3():
    # ---------- Parámetros ----------
    NH_LENGTH = 1.01
    SHADOW_Z  = -0.55
    COLORS = {
        'N': '#1B5E20',
        'H': '#A5D6A7',
        'BOND': '#66BB6A'
    }
    RADII = {'N': 0.34, 'H': 0.18, 'BOND': 0.10}

    # ---------- Utilidades geométricas ----------
    def sphere_mesh(center, r=1.0, nu=36, nv=18):
        u = np.linspace(0, 2*np.pi, nu)
        v = np.linspace(0, np.pi, nv)
        u, v = np.meshgrid(u, v)
        x = center[0] + r*np.cos(u)*np.sin(v)
        y = center[1] + r*np.sin(u)*np.sin(v)
        z = center[2] + r*np.cos(v)
        return x.ravel(), y.ravel(), z.ravel()

    def cylinder_mesh(p0, p1, r=0.10, seg=36, slc=12):
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        v = p1 - p0
        L = np.linalg.norm(v)
        if L == 0:
            return np.array([]), np.array([]), np.array([])
        v = v / L

        a = np.array([1,0,0]) if abs(v[0]) < 0.9 else np.array([0,1,0])
        n1 = np.cross(v, a); n1 /= np.linalg.norm(n1)
        n2 = np.cross(v, n1); n2 /= np.linalg.norm(n2)

        th = np.linspace(0, 2*np.pi, seg)
        zz = np.linspace(0, L, slc)
        th, zz = np.meshgrid(th, zz)

        x = p0[0] + v[0]*zz + r*(n1[0]*np.cos(th) + n2[0]*np.sin(th))
        y = p0[1] + v[1]*zz + r*(n1[1]*np.cos(th) + n2[1]*np.sin(th))
        z = p0[2] + v[2]*zz + r*(n1[2]*np.cos(th) + n2[2]*np.sin(th))
        return x.ravel(), y.ravel(), z.ravel()

    # ---------- Piezas de la escena ----------
    def add_shadow(fig, c, r, darkness=0.35):
        t = np.linspace(0, 2*np.pi, 60)
        x = c[0] + (r*1.25)*np.cos(t)
        y = c[1] + (r*0.85)*np.sin(t)
        z = np.full_like(x, SHADOW_Z)
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            color=f'rgba(10,10,10,{darkness:.3f})',
            opacity=1.0, showscale=False, hoverinfo='skip',
            i=None, j=None, k=None
        ))

    def add_atom(fig, pos, kind):
        x, y, z = sphere_mesh(pos, RADII[kind], 40, 22)
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            color=COLORS[kind],
            opacity=1.0, alphahull=0, flatshading=False,
            name=kind, hovertext=kind, hoverinfo='text'
        ))

    def add_bond(fig, p0, p1):
        x, y, z = cylinder_mesh(p0, p1, RADII['BOND'])
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            color=COLORS['BOND'],
            opacity=1.0, name='bond', hoverinfo='skip'
        ))

    def add_plane(fig, size=2.6):
        xx = np.linspace(-size, size, 2)
        yy = np.linspace(-size, size, 2)
        XX, YY = np.meshgrid(xx, yy)
        ZZ = np.full_like(XX, SHADOW_Z - 0.002)
        fig.add_trace(go.Surface(
            x=XX, y=YY, z=ZZ,
            showscale=False, opacity=0.08,
            colorscale=[[0,'rgb(200,200,200)'],[1,'rgb(200,200,200)']],
            hoverinfo='skip'
        ))

    # ---------- Geometría NH3 ----------
    base_dirs = np.array([
        [ 1, -1, -1],
        [-1,  1, -1],
        [-1, -1,  1],
    ], dtype=float)
    base_dirs = base_dirs / np.linalg.norm(base_dirs, axis=1)[:, None] * NH_LENGTH

    N = np.array([0.0, 0.0, 0.0])
    H1, H2, H3 = base_dirs

    # ---------- Construcción de la figura ----------
    fig = go.Figure()

    add_shadow(fig, N,  RADII['N'], darkness=0.45)
    for H in (H1, H2, H3):
        add_shadow(fig, H, RADII['H'], darkness=0.25)

    add_atom(fig, N,  'N')
    add_atom(fig, H1, 'H')
    add_atom(fig, H2, 'H')
    add_atom(fig, H3, 'H')

    add_bond(fig, N, H1)
    add_bond(fig, N, H2)
    add_bond(fig, N, H3)

    add_plane(fig)

    fig.update_layout(
        title="Amoniaco (NH₃) — vista 3D (tonos verdes)",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data',
            camera=dict(eye=dict(x=1.6, y=-1.2, z=0.9))
        ),
        margin=dict(l=10, r=10, t=50, b=10),
        showlegend=False,
    )
    return fig

#----- Espectro IR NH3 -----
def dibujar_ir():
    # ---------- Eje de número de onda (4000 → 400 cm⁻1) ----------
    wavenumber = np.linspace(4000, 400, 2000)

    # ---------- Función generadora de picos gaussianos ----------
    def gauss(x, centro, ancho, intensidad):
        return intensidad * np.exp(-0.5 * ((x - centro) / ancho) ** 2)

    # ---------- Señales simuladas ----------
    polyamide6 = (
        gauss(wavenumber, 3300, 80, 1.0) +
        gauss(wavenumber, 1630, 50, 0.8) +
        gauss(wavenumber, 1540, 40, 0.6)
    )

    water = (
        gauss(wavenumber, 3400, 120, 1.0) +
        gauss(wavenumber, 1650, 80, 0.7)
    )

    mix = polyamide6 + 0.8 * water

    # ---------- Gráfico ----------
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(wavenumber, polyamide6, label="Poliamida 6", color="black", lw=1.4)
    ax.plot(wavenumber, water, label="Agua", color="green", lw=1.4)
    ax.plot(wavenumber, mix, label="Poliamida 6 + Agua", color="red", lw=1.4)

    ax.invert_xaxis()

    ax.set_title("Espectro IR simulado")
    ax.set_xlabel("Número de onda (cm⁻¹)")
    ax.set_ylabel("Absorbancia (a.u.)")
    ax.legend()
    ax.grid(alpha=0.3)

    return fig

#----- Gráfico Optimizado -----
def dibujar_conjunto_nh3():

    # --- Apariencia  ---
    COL_N = "#1B5E20"
    COL_H = "#A5D6A7"
    COL_BOND = "#81C784"

    # --- N (centros) a lo largo de una cadena zig-zag---
    main_atoms = np.array([
        [0.0, 6.0, 0.0],
        [0.3, 5.0, 0.0],
        [-0.3, 4.0, 0.0],
        [0.3, 3.0, 0.0],
        [-0.3, 2.0, 0.0],
        [0.3, 1.0, 0.0],
        [-0.3, 0.0, 0.0]
    ], dtype=float)

    # ---------- Helpers geométricos ----------
    def create_sphere(center, radius, color):
        u, v = np.mgrid[0:2*np.pi:12j, 0:np.pi:6j]
        x = radius * np.cos(u) * np.sin(v) + center[0]
        y = radius * np.sin(u) * np.sin(v) + center[1]
        z = radius * np.cos(v) + center[2]
        return go.Surface(
            x=x, y=y, z=z,
            colorscale=[[0, color], [1, color]],
            showscale=False, hoverinfo='skip', opacity=1
        )

    def create_cylinder(p0, p1, radius, color, resolution=8):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        v = p1 - p0
        L = np.linalg.norm(v)
        if L == 0:
            return None
        v /= L

        a = np.array([1, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1, 0])
        n1 = np.cross(v, a); n1 /= np.linalg.norm(n1)
        n2 = np.cross(v, n1); n2 /= np.linalg.norm(n2)

        t = np.linspace(0, L, 2)
        th = np.linspace(0, 2*np.pi, resolution)
        t, th = np.meshgrid(t, th)

        X = p0[0] + v[0]*t + radius*np.sin(th)*n1[0] + radius*np.cos(th)*n2[0]
        Y = p0[1] + v[1]*t + radius*np.sin(th)*n1[1] + radius*np.cos(th)*n2[1]
        Z = p0[2] + v[2]*t + radius*np.sin(th)*n1[2] + radius*np.cos(th)*n2[2]
        return go.Surface(
            x=X, y=Y, z=Z,
            colorscale=[[0, color], [1, color]],
            showscale=False, hoverinfo='skip'
        )

    # ---------- Offsets de H para NH3 ----------
    def nh3_h_offsets(bond_len=0.55, lift=0.15):
        base = np.array([
            [ 1,  1,  1],
            [ 1, -1, -1],
            [-1,  1, -1],
        ], dtype=float)
        base = base / np.linalg.norm(base, axis=1)[:, None]
        vecs = base * bond_len
        vecs[:, 1] += lift
        return vecs.tolist()

    # ---------- Construcción de la figura ----------
    fig = go.Figure()

    # N (esferas) y enlaces N–N entre consecutivos
    for i, pos in enumerate(main_atoms):
        fig.add_trace(create_sphere(pos, radius=0.25, color=COL_N))
        if i < len(main_atoms) - 1:
            fig.add_trace(create_cylinder(main_atoms[i], main_atoms[i+1], 0.04, COL_BOND))

    # Para cada N, añadimos 3 H (satélites) con enlaces N–H
    for center in main_atoms:
        for off in nh3_h_offsets():
            h_pos = center + np.array(off, float)
            fig.add_trace(create_sphere(h_pos, radius=0.12, color=COL_H))
            fig.add_trace(create_cylinder(center, h_pos, 0.025, COL_BOND))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data',
            bgcolor='rgb(14,17,23)'
        ),
        margin=dict(l=0, r=0, t=0, b=0)
    )
    return fig

#----- Gráfico del Modelo 2D NH3 -----
def dibujar_nh3_2d():
    # ---- Apariencia ----
    COL_N_FILL = "#1B5E20"
    COL_N_EDGE = "#0D3D0D"

    COL_H_FILL = "#A5D6A7"
    COL_H_EDGE = "#4CAF50"

    COL_BOND = "#66BB6A"
    COL_BOND_INNER = "#C8E6C9"
    BG_COLOR = "#FFFFFF"

    R_N, R_H = 1.45, 1.05
    BOND_W, BOND_W_INNER = 28, 12

    # ---- Geometría NH3 ----
    NH = 3.0
    ANGLE = 120
    N = np.array([0.0, 0.0])

    H_positions = []
    for i in range(3):
        theta = math.radians(90 + i * ANGLE)
        H_positions.append(N + np.array([NH * math.cos(theta),
                                         -NH * math.sin(theta)]))

    # ---- Helpers ----
    def draw_bond(ax, p0, p1):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                color=COL_BOND, linewidth=BOND_W, solid_capstyle="round", zorder=1)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                color=COL_BOND_INNER, linewidth=BOND_W_INNER, solid_capstyle="round", zorder=1.1)

    def glossy_sphere(ax, center, r, face, edge, edge_w=3.0,
                      highlight_shift=(-0.45, 0.45), highlight_alpha=0.40):
        shadow = Circle((center[0]+0.25, center[1]-0.25), r*1.02,
                        facecolor="black", edgecolor="none", alpha=0.18, zorder=0.4)
        ax.add_patch(shadow)
        base = Circle(center, r, facecolor=face, edgecolor=edge,
                      linewidth=edge_w, zorder=2)
        ax.add_patch(base)
        hx, hy = highlight_shift
        hi1 = Circle((center[0]+hx, center[1]+hy), r*0.78,
                     facecolor="white", edgecolor="none",
                     alpha=highlight_alpha*0.55, zorder=3)
        ax.add_patch(hi1)
        hi2 = Circle((center[0]+hx*0.55, center[1]+hy*0.55), r*0.38,
                     facecolor="white", edgecolor="none",
                     alpha=highlight_alpha, zorder=3)
        ax.add_patch(hi2)

    # ---- Render principal ----
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    for H in H_positions:
        draw_bond(ax, N, H)

    glossy_sphere(ax, N,  R_N, COL_N_FILL, COL_N_EDGE,
                  edge_w=3.5, highlight_shift=(-0.55, 0.55))
    for H in H_positions:
        glossy_sphere(ax, H, R_H, COL_H_FILL, COL_H_EDGE,
                      highlight_shift=(-0.55, 0.55))

    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-6.0, 6.0)

    fig.tight_layout()
    return fig

#----- Contenedor de Moléculas -----
def contenedor_molecular(
    n_molecules: int = 400,
    atoms_per_molecule: int = 6,
    box: float = 80.0,
    jitter_scale: float = 2.0,
    seed: int = 0,
    marker_size: int = 3,
    marker_opacity: float = 0.8,
    marker_color: str = "lightgreen",
):

    # ---------- Generación de moléculas ----------
    rng = np.random.default_rng(seed)

    def _random_molecule(center: np.ndarray) -> np.ndarray:
        """
        Crea 'atoms_per_molecule' puntos con distribución normal
        alrededor de 'center' con desviación 'jitter_scale'.
        """
        return rng.normal(0.0, jitter_scale, size=(atoms_per_molecule, 3)) + center

    centers = rng.uniform(2.0, box - 2.0, size=(n_molecules, 3))
    molecules = [_random_molecule(c) for c in centers]

    # ---------- Preparar datos para graficar ----------
    if molecules:
        coords = np.vstack(molecules)
        xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]
    else:
        xs = ys = zs = np.array([])

    # ---------- Construcción de la caja (aristas) ----------
    def _box_edges(L: float):
        edges = [
            (0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0), (0, 0, 0),

            (0, 0, L), (L, 0, L), (L, L, L), (0, L, L), (0, 0, L),

            (L, 0, L), (L, 0, 0), (L, L, 0), (L, L, L), (0, L, L), (0, L, 0)
        ]
        x, y, z = zip(*edges)
        return list(x), list(y), list(z)

    bx, by, bz = _box_edges(box)

    # ---------- Visualización 3D ----------
    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode="markers",
        marker=dict(size=marker_size, color=marker_color, opacity=marker_opacity),
        name="Átomos"
    ))

    fig.add_trace(go.Scatter3d(
        x=bx, y=by, z=bz,
        mode="lines",
        line=dict(width=3),
        name="Caja"
    ))

    fig.update_scenes(aspectmode="data")
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False)
        ),
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0),
        title=f"Conjunto de {n_molecules} moléculas sintéticas en caja {box} Å"
    )

    return fig

#----- Trabajo de Adhesión -----
def graficar_trabajo_adhesion():
    # ---------- Datos ----------
    x_h2o = np.array([0, 5, 10, 15, 20], dtype=float)

    y_vdw_contacto = np.array([2.1, 0.85, 0.60, 0.08, 0.05], dtype=float)
    y_ener_pot     = np.array([2.35, 1.05, 0.70, 0.10, 0.06], dtype=float)

    # ---------- Gráfico ----------
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=120)

    ax.plot(
        x_h2o, y_vdw_contacto,
        color="#FF02F2", marker="o", linewidth=2, label="VDW + Contacto"
    )
    ax.plot(
        x_h2o, y_ener_pot,
        color="#33FF00", marker="^", linewidth=2, label="Energía Potencial"
    )

    ax.set_title("Trabajo de Adhesión vs %NH₃", fontsize=13, fontweight="bold")
    ax.set_xlabel("% NH₃", fontsize=11)
    ax.set_ylabel("Energía (J/m²)", fontsize=11)

    ax.legend(title="Tipo de Energía")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    ax.set_xticks([0, 5, 10, 15, 20])

    fig.tight_layout()
    return fig

#----- Molécula Teórica -----
def mostrar_rdf():
    # ---------- Parámetros ----------
    n_bins = 75
    box_size = 3.0
    r_max = box_size / 2
    r_min = 0.25 

    # Carpeta de modelos
    ruta_modelos = os.path.join(os.path.dirname(__file__), "modelos")

    def leer_coordenadas_nh3(file_path: str) -> np.ndarray:
        coords = []
        try:
            with open(file_path, "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 6 and parts[0].endswith("NH3"):
                        x, y, z = map(float, parts[3:6])
                        coords.append([x, y, z])
        except Exception as e:
            st.warning(f"No se pudo leer {file_path}: {e}")
        return np.array(coords, dtype=float)

    def calcular_rdf(posiciones: np.ndarray, n_bins: int, r_max: float,
                     box_size: float, r_min: float = 0.25):
        
        if posiciones.size == 0:
            return np.array([]), np.array([])

        n = len(posiciones)
        distancias = []

        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(posiciones[i] - posiciones[j])
                if d >= r_min:
                    distancias.append(d)

        distancias = np.array(distancias, dtype=float)
        hist, edges = np.histogram(distancias, bins=n_bins, range=(0, r_max))

        r = 0.5 * (edges[1:] + edges[:-1])
        densidad = n / (box_size ** 3)

        shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        normalizacion = shell_vol * densidad

        normalizacion = np.where(normalizacion == 0, 1.0, normalizacion)
        g_r = hist / (normalizacion * n)
        return r, g_r


    n_puntos_demo = 200
    pos_random = np.random.rand(n_puntos_demo, 3) * box_size
    r_rand, g_rand = calcular_rdf(pos_random, n_bins, r_max, box_size, r_min=r_min)

    # Lista de modelos
    modelos = {
        "Modelo 1 (nh3.txt)": os.path.join(ruta_modelos, "nh3.txt"),
        "Modelo 2 (nh3_frame.txt)": os.path.join(ruta_modelos, "nh3_frame.txt"),
    }

    # ---------- Gráfico ----------
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=120)

    verde_base = "#F81313"
    verde_claro = "#CEB00A"
    verde_med   = "#016FFF"

    if r_rand.size:
        ax.plot(r_rand, g_rand, label="NH₃ (modelo teórico)", color=verde_claro, lw=2)

    ymax_vals = [g_rand.max() if g_rand.size else 1.0]

    for i, (nombre, path) in enumerate(modelos.items(), start=1):
        if os.path.exists(path):
            coords = leer_coordenadas_nh3(path)
            r, g = calcular_rdf(coords, n_bins, r_max, box_size, r_min=r_min)
            if r.size:
                color = [verde_base, verde_med][(i - 1) % 2]
                ax.plot(r, g, label=nombre, lw=2, color=color)
                ymax_vals.append(g.max() if g.size else 1.0)
            else:
                st.warning(f"Archivo sin datos válidos: {path}")
        else:
            st.warning(f"No se encontró el archivo: {path}")

    ax.set_xlabel("r (nm)")
    ax.set_ylabel("g(r)")
    ax.set_title("Función de Distribución Radial (RDF) — NH₃")
    ax.legend()
    ax.grid(alpha=0.35, linestyle="--", linewidth=0.8)

    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, max(ymax_vals) * 1.10 if ymax_vals else 2.0)

    st.pyplot(fig)

# ---------- MAIN ----------
def main():
    # Menú de navegación
    option = st.sidebar.radio("Selecciona una sección", [
        "Molecula 3D", "Molécula 2D", "Conjunto de moléculas", "Contenedor de moleculas", 
        "Espectro IR", "Trabajo de adhesión porcentual", "Molécula teórica"
    ])

    if option == "Molecula 3D":
        fig = dibujar_nh3()
        st.title("Molécula de NH₃ en 3D")
        st.write("Visualización interactiva usando Plotly y Streamlit")
        st.plotly_chart(fig, use_container_width=True)
        
    elif option == "Molécula 2D":
        st.title("Molécula")
        fig = dibujar_nh3_2d()
        st.pyplot(fig)
        
    elif option == "Conjunto de moléculas":
        st.title("Conjunto de moléculas")
        fig = dibujar_conjunto_nh3()
        st.plotly_chart(fig, use_container_width=True)
        
    elif option == "Contenedor de moleculas":
        st.title("Contenedor de moléculas")
        fig = contenedor_molecular()
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Espectro IR":
        st.title("Espectro IR")
        fig = dibujar_ir()
        st.pyplot(fig)
        
    elif option == "Trabajo de adhesión porcentual":
        st.title("Trabajo de adhesión porcentual")
        fig = graficar_trabajo_adhesion()
        st.pyplot(fig)

    elif option == "Molécula teórica":
        st.title("Molécula teórica")
        mostrar_rdf()
        
# ----- Datos extraídos del PDF (ORCA) -----
PDF_ESPECTROS = {
    "Acetaldehído": {
        "frecuencia": [150.63, 508.22, 774.58, 890.83, 1129.96, 1130.84, 1381.22, 1422.09, 1462.51, 1471.70, 1811.88, 2900.90, 3032.54, 3090.11, 3153.38],
        "escala": 0.9679,  # B3LYP/6-31+G(d,p)
        "frecuencia_escalada": [145.79, 491.91, 749.72, 862.23, 1093.69, 1094.54, 1336.88, 1376.44, 1415.56, 1424.46, 1753.72, 2807.78, 2935.20, 2990.92, 3052.16],
        "experimental": [None, 519.15, None, 935.59, 1130.43, None, 1371.13, 1409.33, None, None, 1725.17, 2820.39, None, 2937.55, 2984.67],
        "actividad_raman": [1.36, 1.34, 5.43, 6.07, 2.72, 1.21, 4.41, 4.88, 13.81, 7.32, 12.03, 162.77, 163.07, 70.03, 50.41]
    },
    "Ácido acético": {
        "frecuencia": [82.81, 422.68, 544.86, 580.17, 669.67, 864.27, 1002.53, 1066.81, 1206.22, 1336.41, 1413.47, 1474.83, 1481.49, 1822.66, 3063.82, 3128.40, 3180.15, 3754.19],
        "escala": 0.9679,
        "frecuencia_escalada": [80.15, 409.11, 527.37, 561.55, 648.17, 836.53, 970.35, 1032.57, 1167.50, 1293.51, 1368.10, 1427.49, 1433.93, 1764.15, 2965.47, 3027.98, 3078.07, 3633.68],
        "experimental": [None, None, None, None, None, None, 983.77, None, 1184.04, None, 1385.13, None, None, 1803.10, None, None, None, 3577.98],
        "actividad_raman": [0.17, 0.33, 1.86, 2.37, 0.38, 11.31, 1.73, 0.41, 2.72, 4.33, 0.74, 9.87, 7.57, 10.82, 135.82, 61.20, 52.55, 96.89]
    }
}


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if not np.any(m):
        return float("nan")
    return float(np.sqrt(np.mean((a[m] - b[m])**2)))


def comparar_espectros_pdf(molecula: str = "Acetaldehído", mostrar: str = "Raman"):
    """
    Compara líneas espectrales del PDF (frecuencia escalada vs experimental) y, si se elige
    Raman, pondera por la actividad reportada en el PDF.
    mostrar: "Raman" | "IR"
    """
    data = PDF_ESPECTROS.get(molecula)
    if data is None:
        st.error(f"Molecula '{molecula}' no disponible.")
        return

    f_calc = np.array(data["frecuencia_escalada"], dtype=float)
    f_exp  = np.array([np.nan if v is None else float(v) for v in data["experimental"]])
    s_raman = np.array(data["actividad_raman"], dtype=float)

    # Normalización para intensidades de visualización
    inten = s_raman if mostrar.lower() == "raman" else np.ones_like(f_calc)
    if inten.max() > 0:
        inten = inten / inten.max()

    rmse = _rmse(f_calc, f_exp)

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=130)

    # "Líneas tipo stick" para calculado
    for x, h in zip(f_calc, inten):
        ax.vlines(x, 0, 0.85*h, linewidth=2)

    # Puntos/varas para experimental
    mask_exp = np.isfinite(f_exp)
    ax.vlines(f_exp[mask_exp], 0, 1.0, linewidth=1.5)
    ax.scatter(f_exp[mask_exp], np.full(mask_exp.sum(), 1.0), s=25)

    ax.invert_xaxis()  # convención IR/Raman
    ax.set_xlabel("Número de onda (cm⁻¹)")
    ax.set_ylabel("Intensidad (u.a.)")
    ax.set_title(f"{molecula} — Comparación {mostrar} (calc. escalado vs experimental)  |  RMSE={rmse:.2f} cm⁻¹")
    ax.grid(alpha=0.25, linestyle="--")
    st.pyplot(fig)


# ---- Extiende el menú ----
_old_radio = "Selecciona una sección"

def main():
    option = st.sidebar.radio("Selecciona una sección", [
        "Molecula 3D", "Molécula 2D", "Conjunto de moléculas", "Contenedor de moleculas",
        "Espectro IR", "Trabajo de adhesión porcentual", "Molécula teórica", "Comparaciones (PDF vs cálculo)"
    ])

    if option == "Molecula 3D":
        fig = dibujar_nh3()
        st.title("Molécula de NH₃ en 3D")
        st.write("Visualización interactiva usando Plotly y Streamlit")
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Molécula 2D":
        st.title("Molécula")
        fig = dibujar_nh3_2d()
        st.pyplot(fig)

    elif option == "Conjunto de moléculas":
        st.title("Conjunto de moléculas")
        fig = dibujar_conjunto_nh3()
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Contenedor de moleculas":
        st.title("Contenedor de moléculas")
        fig = contenedor_molecular()
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Espectro IR":
        st.title("Espectro IR")
        fig = dibujar_ir()
        st.pyplot(fig)

    elif option == "Trabajo de adhesión porcentual":
        st.title("Trabajo de adhesión porcentual")
        fig = graficar_trabajo_adhesion()
        st.pyplot(fig)

    elif option == "Molécula teórica":
        st.title("Molécula teórica")
        mostrar_rdf()

    elif option == "Comparaciones (PDF vs cálculo)":
        st.title("Comparaciones: cálculo escalado vs datos PDF (ORCA)")
        with st.sidebar.expander("Opciones de comparación"):
            st.markdown("Selecciona la molécula y el tipo de espectro para superponer **frecuencias** y ver el **RMSE**.")
        molec = st.selectbox("Molecula", list(PDF_ESPECTROS.keys()))
        tipo = st.radio("Tipo de comparación", ["Raman", "IR"], horizontal=True)
        comparar_espectros_pdf(molecula=molec, mostrar=tipo)

if __name__ == "__main__":
    main()