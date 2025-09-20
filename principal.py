import math
from turtle import pd
from matplotlib.patches import Circle
import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo
import streamlit as st
import os
import matplotlib.pyplot as plt
import pandas as pds
import streamlit as st
from streamlit_option_menu import option_menu
import base64
import pandas as pd

#Adalid //GRAFICO: MODELO 3D
def dibujar_h2o():
    # ---------- Parámetros ----------
    OH_LENGTH = 0.9584   # longitud O-H en Å
    ANGLE_DEG = 104.45   # ángulo H-O-H en grados
    SHADOW_Z = -0.55     # plano de sombras

    DEFAULT_COLORS = {
        'O': 'rgb(200,30,30)',      # rojo
        'H': 'rgb(220,220,220)',    # blanco/gris claro
        'BOND': 'rgb(120,120,120)'  # gris
    }
    RADII = {'O': 0.35, 'H': 0.18, 'BOND': 0.10}

    # ---------- Funciones internas ----------
    def sphere_mesh(center, radius=1.0, n_u=30, n_v=30):
        u = np.linspace(0, 2*np.pi, n_u)
        v = np.linspace(0, np.pi, n_v)
        u, v = np.meshgrid(u, v)
        x = center[0] + radius * np.cos(u) * np.sin(v)
        y = center[1] + radius * np.sin(u) * np.sin(v)
        z = center[2] + radius * np.cos(v)
        return x.ravel(), y.ravel(), z.ravel()

    def cylinder_mesh(p0, p1, radius=0.1, segments=30, slices=10):
        v = p1 - p0
        length = np.linalg.norm(v)
        if length == 0:
            return np.array([]), np.array([]), np.array([])
        v_unit = v / length
        not_parallel = np.array([1,0,0]) if abs(v_unit[0]) < 0.9 else np.array([0,1,0])
        n1 = np.cross(v_unit, not_parallel)
        n1 /= np.linalg.norm(n1)
        n2 = np.cross(v_unit, n1)
        n2 /= np.linalg.norm(n2)
        theta = np.linspace(0, 2*np.pi, segments)
        z = np.linspace(0, length, slices)
        theta, z = np.meshgrid(theta, z)
        x = p0[0] + (v_unit[0] * z) + radius * (n1[0]*np.cos(theta) + n2[0]*np.sin(theta))
        y = p0[1] + (v_unit[1] * z) + radius * (n1[1]*np.cos(theta) + n2[1]*np.sin(theta))
        zz = p0[2] + (v_unit[2] * z) + radius * (n1[2]*np.cos(theta) + n2[2]*np.sin(theta))
        return x.ravel(), y.ravel(), zz.ravel()

    def add_shadow(fig, center, radius, darkness=0.35):
        ux = np.linspace(0, 2*np.pi, 60)
        x = center[0] + (radius * 1.25) * np.cos(ux)
        y = center[1] + (radius * 0.85) * np.sin(ux)
        z = np.ones_like(x) * SHADOW_Z
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            color=f'rgba(10,10,10,{darkness:.3f})',
            opacity=1.0,
            showscale=False,
            hoverinfo='skip',
            i=None, j=None, k=None
        ))

    def add_atom(fig, position, atom_type):
        x, y, z = sphere_mesh(position, RADII[atom_type], 36, 18)
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            color=DEFAULT_COLORS.get(atom_type, 'gray'),
            opacity=1.0,
            alphahull=0,
            flatshading=False,
            name=atom_type,
            hovertext=atom_type,
            hoverinfo='text'
        ))

    def add_bond(fig, p0, p1):
        x, y, z = cylinder_mesh(p0, p1, RADII['BOND'])
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            color=DEFAULT_COLORS.get('BOND', 'gray'),
            opacity=1.0,
            name='bond',
            hoverinfo='skip'
        ))

    def add_plane(fig, size=2.5):
        xx = np.linspace(-size, size, 2)
        yy = np.linspace(-size, size, 2)
        XX, YY = np.meshgrid(xx, yy)
        ZZ = np.ones_like(XX) * (SHADOW_Z - 0.001)
        fig.add_trace(go.Surface(
            x=XX, y=YY, z=ZZ,
            showscale=False,
            opacity=0.08,
            colorscale=[[0, 'rgb(200,200,200)'], [1, 'rgb(200,200,200)']],
            hoverinfo='skip'
        ))

    # ---------- Construcción de la molécula ----------
    fig = go.Figure()
    angle = np.deg2rad(ANGLE_DEG) / 2
    h1 = np.array([OH_LENGTH * np.sin(angle),  OH_LENGTH * np.cos(angle), 0.0])
    h2 = np.array([-OH_LENGTH * np.sin(angle), OH_LENGTH * np.cos(angle), 0.0])
    o  = np.array([0.0, 0.0, 0.0])

    add_shadow(fig, o, RADII['O'], darkness=0.45)
    add_shadow(fig, h1, RADII['H'], darkness=0.22)
    add_shadow(fig, h2, RADII['H'], darkness=0.22)

    add_atom(fig, o, 'O')
    add_atom(fig, h1, 'H')
    add_atom(fig, h2, 'H')

    add_bond(fig, o, h1)
    add_bond(fig, o, h2)

    add_plane(fig)

    fig.update_layout(
        title="Molécula de agua (H₂O) — vista 3D",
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

#Adalid //GRAFICO IR
def dibujar_ir():
    # -------- Datos (4000 → 400 cm-1)
    wavenumber = np.linspace(4000, 400, 2000)

    def gaussian(x, mu, sigma, intensidad):
        return intensidad * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    # Poliamida 6 (simulado)
    polyamide6 = (
        gaussian(wavenumber, 3300, 80, 1.00) +  # N-H stretch
        gaussian(wavenumber, 1630, 50, 0.80) +  # C=O stretch
        gaussian(wavenumber, 1540, 40, 0.60)    # N-H bend
    )

    # Agua (H2O)
    water = (
        gaussian(wavenumber, 3400, 120, 1.00) +  # O-H stretch
        gaussian(wavenumber, 1650, 80, 0.70)     # H-O-H bending
    )

    # Mezcla
    polyamide6_water = polyamide6 + 0.8 * water

    # -------- Graficar
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(wavenumber, polyamide6, label="Poliamida 6", color="black", linewidth=1.4)
    ax.plot(wavenumber, water, label="Agua", color="green", linewidth=1.4)
    ax.plot(wavenumber, polyamide6_water, label="Poliamida 6 + Agua", color="red", linewidth=1.4)

    ax.invert_xaxis()
    ax.set_title("Espectro IR")
    ax.set_xlabel("Número de onda (cm⁻1)")
    ax.set_ylabel("Absorbancia (a.u.)")
    ax.legend()
    ax.grid(alpha=0.3)

    return fig

#Adalid //GRAFICO: MOLECULAS (optimizado)
def dibujar_conjunto_h2o():
    # =========================
    # 🎨 Colores y posiciones
    # =========================
    main_colors = ["rgb(51,153,255)"] + ["rgb(77,230,77)"]*6
    satellite_colors = [
        ["white", "white"],
        ["rgb(255,102,102)"],
        ["white", "white"],
        ["white"],
        ["white", "white"],
        ["white", "white"],
        ["white", "white", "white"]
    ]

    main_atoms = np.array([
        [0, 6, 0],
        [0.3, 5, 0],
        [-0.3, 4, 0],
        [0.3, 3, 0],
        [-0.3, 2, 0],
        [0.3, 1, 0],
        [-0.3, 0, 0]
    ])

    # =========================
    # Funciones internas
    # =========================
    def create_sphere(center, radius, color):
        # malla más ligera
        u, v = np.mgrid[0:2*np.pi:12j, 0:np.pi:6j]
        x = radius * np.cos(u) * np.sin(v) + center[0]
        y = radius * np.sin(u) * np.sin(v) + center[1]
        z = radius * np.cos(v) + center[2]
        return go.Surface(
            x=x, y=y, z=z,
            colorscale=[[0, color], [1, color]],
            showscale=False,
            hoverinfo='skip',
            opacity=1
        )

    def create_cylinder(p0, p1, radius, color, resolution=8):
        p0, p1 = np.array(p0), np.array(p1)
        v = p1 - p0
        length = np.linalg.norm(v)
        if length == 0:
            return None
        v /= length
        not_v = np.array([1, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1, 0])
        n1 = np.cross(v, not_v); n1 /= np.linalg.norm(n1)
        n2 = np.cross(v, n1)
        t = np.linspace(0, length, 2)
        theta = np.linspace(0, 2*np.pi, resolution)
        t, theta = np.meshgrid(t, theta)
        X = p0[0] + v[0]*t + radius*np.sin(theta)*n1[0] + radius*np.cos(theta)*n2[0]
        Y = p0[1] + v[1]*t + radius*np.sin(theta)*n1[1] + radius*np.cos(theta)*n2[1]
        Z = p0[2] + v[2]*t + radius*np.sin(theta)*n1[2] + radius*np.cos(theta)*n2[2]
        return go.Surface(
            x=X, y=Y, z=Z,
            colorscale=[[0, color], [1, color]],
            showscale=False,
            hoverinfo='skip'
        )

    # =========================
    # Construcción de la figura
    # =========================
    fig = go.Figure()

    # Átomos principales
    for i, pos in enumerate(main_atoms):
        fig.add_trace(create_sphere(pos, 0.25, main_colors[i]))

    # Enlaces principales
    for i in range(len(main_atoms) - 1):
        fig.add_trace(create_cylinder(main_atoms[i], main_atoms[i+1], 0.04, "lightgray"))

    # Satélites
    for i, center in enumerate(main_atoms):
        satellites = satellite_colors[i]
        if i == 2:
            positions = [[-0.7, 0.5, 0.5], [-1.0, 0.6, -0.4]]
        elif i == 4:
            positions = [[-0.8, 0.3, 0.4], [-0.8, 0.3, -0.4]]
        elif i == 5:
            positions = [[0.8, 0.3, 0.4], [0.8, 0.3, -0.4]]
        elif i == 6:
            positions = [[0.5, -0.4, 0], [-0.5, -0.4, 0], [0, -0.4, 0.6]]
        else:
            angle_step = 2*np.pi / len(satellites)
            positions = [[0.5*np.cos(j*angle_step), 0.2, 0.5*np.sin(j*angle_step)] for j in range(len(satellites))]

        for j, sat_color in enumerate(satellites):
            sat_pos = center + np.array(positions[j])
            fig.add_trace(create_sphere(sat_pos, 0.12, sat_color))
            fig.add_trace(create_cylinder(center, sat_pos, 0.025, "lightgray"))

    # Ajustes de visualización
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data',
            bgcolor='rgb(14,17,23,255)'
        ),
        margin=dict(l=0, r=0, t=0, b=0)
    )

    return fig


    # -------- Apariencia (colores y tamaños) --------
    COL_O_FILL = "#E53935"      # rojo oxígeno
    COL_O_EDGE = "#9C1F1A"

    COL_H_FILL = "#1565C0"      # azul hidrógeno
    COL_H_EDGE = "#0D3D7A"

    COL_BOND   = "#BCC2CB"      # enlaces gris claro
    COL_BOND_INNER = "#E6E9ED"  # trazo interior
    BG_COLOR   = "#FFFFFF"      # fondo

    # Tamaños visuales
    R_O = 1.35
    R_H = 1.05
    BOND_W = 30
    BOND_W_INNER = 14

    # Geometría H₂O (solo visual)
    OH = 3.1
    HALF_ANGLE = math.radians(104.5/2)

    O  = np.array([0.0, 2.0])
    H1 = O + np.array([-OH*math.sin(HALF_ANGLE), -OH*math.cos(HALF_ANGLE)])
    H2 = O + np.array([ OH*math.sin(HALF_ANGLE), -OH*math.cos(HALF_ANGLE)])

    # -------- utilidades internas --------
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

        base = Circle(center, r, facecolor=face, edgecolor=edge, linewidth=edge_w, zorder=2)
        ax.add_patch(base)

        hx, hy = highlight_shift
        hi1 = Circle((center[0]+hx, center[1]+hy), r*0.78,
                     facecolor="white", edgecolor="none", alpha=highlight_alpha*0.55, zorder=3)
        ax.add_patch(hi1)

        hi2 = Circle((center[0]+hx*0.55, center[1]+hy*0.55), r*0.38,
                     facecolor="white", edgecolor="none", alpha=highlight_alpha, zorder=3)
        ax.add_patch(hi2)

    # -------- render principal --------
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    # Enlaces
    draw_bond(ax, O, H1)
    draw_bond(ax, O, H2)

    # Esferas
    glossy_sphere(ax, O,  R_O, COL_O_FILL, COL_O_EDGE, edge_w=3.5, highlight_shift=(-0.55, 0.55))
    glossy_sphere(ax, H1, R_H, COL_H_FILL, COL_H_EDGE, highlight_shift=(-0.55, 0.55))
    glossy_sphere(ax, H2, R_H, COL_H_FILL, COL_H_EDGE, highlight_shift=(-0.55, 0.55))

    # Estética
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.set_xlim(-6.6, 6.6)
    ax.set_ylim(-3.8, 5.0)

    fig.tight_layout()
    return fig

#Frank //MOLECULA 2D
def render_h2o_blue_style():
    # -------- Apariencia (colores y tamaños) --------
    COL_O_FILL = "#E53935"      # rojo oxígeno
    COL_O_EDGE = "#9C1F1A"

    COL_H_FILL = "#1565C0"      # azul hidrógeno
    COL_H_EDGE = "#0D3D7A"

    COL_BOND   = "#BCC2CB"      # enlaces gris claro
    COL_BOND_INNER = "#E6E9ED"  # trazo interior
    BG_COLOR   = "#FFFFFF"      # fondo

    # Tamaños visuales
    R_O = 1.35
    R_H = 1.05
    BOND_W = 30
    BOND_W_INNER = 14

    # Geometría H₂O (solo visual)
    OH = 3.1
    HALF_ANGLE = math.radians(104.5/2)

    O  = np.array([0.0, 2.0])
    H1 = O + np.array([-OH*math.sin(HALF_ANGLE), -OH*math.cos(HALF_ANGLE)])
    H2 = O + np.array([ OH*math.sin(HALF_ANGLE), -OH*math.cos(HALF_ANGLE)])

    # -------- utilidades internas --------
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

        base = Circle(center, r, facecolor=face, edgecolor=edge, linewidth=edge_w, zorder=2)
        ax.add_patch(base)

        hx, hy = highlight_shift
        hi1 = Circle((center[0]+hx, center[1]+hy), r*0.78,
                     facecolor="white", edgecolor="none", alpha=highlight_alpha*0.55, zorder=3)
        ax.add_patch(hi1)

        hi2 = Circle((center[0]+hx*0.55, center[1]+hy*0.55), r*0.38,
                     facecolor="white", edgecolor="none", alpha=highlight_alpha, zorder=3)
        ax.add_patch(hi2)

    # -------- render principal --------
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    # Enlaces
    draw_bond(ax, O, H1)
    draw_bond(ax, O, H2)

    # Esferas
    glossy_sphere(ax, O,  R_O, COL_O_FILL, COL_O_EDGE, edge_w=3.5, highlight_shift=(-0.55, 0.55))
    glossy_sphere(ax, H1, R_H, COL_H_FILL, COL_H_EDGE, highlight_shift=(-0.55, 0.55))
    glossy_sphere(ax, H2, R_H, COL_H_FILL, COL_H_EDGE, highlight_shift=(-0.55, 0.55))

    # Estética
    ax.set_aspect("equal", adjustable="box")  # ✅ corrección aquí
    ax.axis("off")
    ax.set_xlim(-6.6, 6.6)
    ax.set_ylim(-3.8, 5.0)

    fig.tight_layout()
    return fig

#Adalid //GRAFICO: CONTENEDOR DE MOLECULAS
def crear_moleculas_sinteticas(
    n_molecules=400,
    atoms_per_molecule=6,
    box=80.0
):
    """Genera un conjunto de moléculas sintéticas y devuelve la figura 3D (Plotly)."""

    # ---------------- Generación de moléculas sintéticas ----------------
    def random_molecule(center, scale=2.0):
        """Genera una 'molécula' sintética como varios puntos alrededor de un centro."""
        coords = np.random.normal(0, scale, size=(atoms_per_molecule, 3)) + center
        return coords

    rng = np.random.default_rng(0)
    molecules = []
    for _ in range(n_molecules):
        center = rng.uniform(2, box - 2, size=3)
        mol = random_molecule(center)
        molecules.append(mol)

    # ---------------- Preparar datos para visualización ----------------
    xs, ys, zs = [], [], []
    for mol in molecules:
        for x, y, z in mol:
            xs.append(x); ys.append(y); zs.append(z)

    # ---------------- Dibujar caja ----------------
    def draw_box(L):
        edges = [
            (0,0,0),(L,0,0),(L,L,0),(0,L,0),(0,0,0),
            (0,0,L),(L,0,L),(L,L,L),(0,L,L),(0,0,L),
            (L,0,L),(L,0,0),(L,L,0),(L,L,L),(0,L,L),(0,L,0)
        ]
        x, y, z = zip(*edges)
        return go.Scatter3d(x=x, y=y, z=z, mode='lines', line=dict(width=3), name='Box')

    # ---------------- Visualización ----------------
    fig = go.Figure()

    # Átomos
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode='markers',
        marker=dict(size=3, color='lightblue', opacity=0.8),
        name="átomos"
    ))

    # Caja
    fig.add_trace(draw_box(box))

    fig.update_scenes(aspectmode='data')
    fig.update_layout(
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0),
        title=f"Conjunto de {n_molecules} moléculas sintéticas en caja {box} Å"
    )

    return fig

#Frank //GRAFICO: TRABAJO DE ADHESION 
def graficar_trabajo_adhesion():
    # ------------------------------------------------------------------------------------
    # Datos base (puedes reemplazar o luego leer desde CSV)
    x_h2o = np.array([0, 5, 10, 15, 20], dtype=float)

    y_vdw_contacto = np.array([2.1, 0.85, 0.60, 0.08, 0.05], dtype=float)
    y_ener_pot = np.array([2.35, 1.05, 0.70, 0.10, 0.06], dtype=float)

    # ------------------------------------------------------------------------------------
    # Gráfico
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=120)

    # Curvas con marcadores
    ax.plot(x_h2o, y_vdw_contacto, marker='o', linewidth=2, label='VDW + Contacto')
    ax.plot(x_h2o, y_ener_pot, marker='^', linewidth=2, label='Energía Potencial')

    # Ejes, título y leyenda
    ax.set_title('Work of Adhesion vs %H2O', fontsize=12)
    ax.set_xlabel('% H2O', fontsize=11)
    ax.set_ylabel('Energy (J/m²)', fontsize=11)
    ax.legend(title='Energy Type')
    ax.grid(True, which='both', linestyle='--', alpha=0.5)

    # Ticks y límites
    ax.set_xticks([0, 5, 10, 15, 20])
    # ax.set_ylim(0, 2.5)  # opcional

    fig.tight_layout()
    return fig

#Frank //GRAFICO: MOLECULA TEÓRICA
def mostrar_rdf():
    # ------------------------------
    # Parámetros generales
    # ------------------------------
    n_bins = 75
    box_size = 3.0
    r_max = box_size / 2

    # Carpeta de modelos relativa a este script
    ruta = os.path.join(os.path.dirname(__file__), "modelos")

    # ------------------------------
    # Funciones internas
    # ------------------------------
    def leer_coordenadas_water(file_path):
        coords = []
        with open(file_path, "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and parts[0].endswith("SOL"):
                    x, y, z = map(float, parts[3:6])
                    coords.append([x, y, z])
        return np.array(coords)

    def calcular_rdf(posiciones, n_bins, r_max, box_size, r_min=0.25):
        distancias = []
        n_moleculas = len(posiciones)

        for i in range(n_moleculas):
            for j in range(i + 1, n_moleculas):
                d = np.linalg.norm(posiciones[i] - posiciones[j])
                if d >= r_min:
                    distancias.append(d)

        distancias = np.array(distancias)
        hist, edges = np.histogram(distancias, bins=n_bins, range=(0, r_max))

        r = 0.5 * (edges[1:] + edges[:-1])
        densidad = n_moleculas / box_size**3
        normalizacion = (4/3) * np.pi * ((edges[1:]**3 - edges[:-1]**3)) * densidad

        g_r = hist / (normalizacion * n_moleculas)
        return r, g_r

    # ------------------------------
    # Calcular RDFs
    # ------------------------------
    # Modelo aleatorio
    n_moleculas = 200
    pos_random = np.random.rand(n_moleculas, 3) * box_size
    r_rand, g_rand = calcular_rdf(pos_random, n_bins, r_max, box_size)

    # Lista de modelos
    modelos = {
        "Modelo 1 (water.txt)": os.path.join(ruta, "water.txt"),
        "Modelo 2 (water_frame.txt)": os.path.join(ruta, "water_frame.txt")
    }

    # ------------------------------
    # Graficar
    # ------------------------------
    fig, ax = plt.subplots()
    ax.plot(r_rand, g_rand, label="Agua (modelo teorico)")

    ymax_values = [g_rand.max()]

    for nombre, path in modelos.items():
        if os.path.exists(path):
            coords = leer_coordenadas_water(path)
            r, g = calcular_rdf(coords, n_bins, r_max, box_size)
            ax.plot(r, g, label=nombre)
            ymax_values.append(g.max())
        else:
            st.warning(f"No se encontró el archivo: {path}")

    ax.set_xlabel("r (nm)")
    ax.set_ylabel("g(r)")
    ax.set_title("Función de distribución radial (RDF)")
    ax.legend()

    # Ajustar ejes
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, max(ymax_values) * 1.1)

    # Mostrar en Streamlit
    st.pyplot(fig)

#raman (by Adalid)
def mostrar_ir_raman(ruta_paso_1):
    """
    Lee un archivo de espectros (IR y Raman) y grafica ambos junto con tablas comparativas.
    """
    # --- Parsear archivo ---
    ir_data, raman_data = [], []
    seccion = None
    with open(ruta_paso_1, "r") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue
            if linea.startswith("IR SPECTRUM"):
                seccion = "IR"
                continue
            elif linea.startswith("RAMAN SPECTRUM"):
                seccion = "RAMAN"
                continue
            elif linea[0].isdigit():  # Datos
                partes = linea.replace(":", "").replace("(", "").replace(")", "").split()
                if seccion == "IR":
                    modo, freq, eps, intensidad, t2, tx, ty, tz = partes
                    ir_data.append({
                        "Mode": int(modo),
                        "Freq (cm^-1)": float(freq),
                        "Eps (L/mol*cm)": float(eps),
                        "Int (km/mol)": float(intensidad),
                        "T^2 (a.u.)": float(t2),
                        "Tx": float(tx),
                        "Ty": float(ty),
                        "Tz": float(tz)
                    })
                elif seccion == "RAMAN":
                    modo, freq, actividad, depol = partes
                    raman_data.append({
                        "Mode": int(modo),
                        "Freq (cm^-1)": float(freq),
                        "Actividad": float(actividad),
                        "Depolarización": float(depol)
                    })

    # Convertir a DataFrames
    df_ir = pd.DataFrame(ir_data)
    df_raman = pd.DataFrame(raman_data)

    # --- Graficar IR ---
    fig_ir, ax_ir = plt.subplots(figsize=(7, 4))
    ax_ir.plot(df_ir["Freq (cm^-1)"], df_ir["Int (km/mol)"], "-o", color="blue")
    ax_ir.set_title("Espectro IR")
    ax_ir.set_xlabel("Frecuencia (cm⁻¹)")
    ax_ir.set_ylabel("Intensidad (km/mol)")

    # --- Graficar Raman ---
    fig_raman, ax_raman = plt.subplots(figsize=(7, 4))
    ax_raman.plot(df_raman["Freq (cm^-1)"], df_raman["Actividad"], "-o", color="green")
    ax_raman.set_title("Espectro Raman")
    ax_raman.set_xlabel("Frecuencia (cm⁻¹)")
    ax_raman.set_ylabel("Actividad")

    # --- Mostrar en Streamlit ---
    st.subheader("Tabla IR")
    st.dataframe(df_ir)

    st.subheader("Espectro IR")
    st.pyplot(fig_ir)

    st.subheader("Tabla Raman")
    st.dataframe(df_raman)

    st.subheader("Espectro Raman")
    st.pyplot(fig_raman)

#entrada para la optimización de las geometrías moleculares (by Adalid)
def comparar_moleculas_orca_vs_agua(ruta_paso_3):
    """
    Lee un archivo de entrada Orca (bloque * xyz),
    grafica la molécula en 3D y la compara con una molécula de agua.
    Además muestra una tabla comparativa de coordenadas.
    """
    simbolos, coords = [], []
    leer = False
    with open(ruta_paso_3, "r") as f:
        for linea in f:
            linea = linea.strip()
            if linea.lower().startswith("* xyz"):
                leer = True
                continue
            if leer:
                if linea.startswith("*"):
                    break
                partes = linea.split()
                if len(partes) == 4:
                    simbolos.append(partes[0])
                    coords.append([float(x) for x in partes[1:]])

    # Agua de referencia
    simbolos_h2o = ["O", "H", "H"]
    coords_h2o = [
        [0.000, 0.000, 0.000],   # O
        [0.958, 0.000, 0.000],   # H
        [-0.239, 0.927, 0.000]   # H
    ]

    # ---- Gráfico 3D ----
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    # Molécula Orca
    xs1, ys1, zs1 = zip(*coords)
    ax.scatter(xs1, ys1, zs1, c="blue", label="Molécula Orca", s=60)
    for sym, (x, y, z) in zip(simbolos, coords):
        ax.text(x, y, z, sym, fontsize=8, color="blue")

    # Agua
    xs2, ys2, zs2 = zip(*coords_h2o)
    ax.scatter(xs2, ys2, zs2, c="red", label="H2O", s=60)
    for sym, (x, y, z) in zip(simbolos_h2o, coords_h2o):
        ax.text(x, y, z, sym, fontsize=8, color="red")

    ax.set_title("Comparación: Molécula Orca vs Agua")
    ax.set_xlabel("X (Å)")
    ax.set_ylabel("Y (Å)")
    ax.set_zlabel("Z (Å)")
    ax.legend()

    st.pyplot(fig)

    # ---- Tabla comparativa ----
    # Ajustamos el tamaño para que ambas listas coincidan
    max_len = max(len(simbolos), len(simbolos_h2o))
    simbolos += ["-"] * (max_len - len(simbolos))
    coords += [[None, None, None]] * (max_len - len(coords))
    simbolos_h2o += ["-"] * (max_len - len(simbolos_h2o))
    coords_h2o += [[None, None, None]] * (max_len - len(coords_h2o))

    data = []
    for s_orca, c_orca, s_h2o, c_h2o in zip(simbolos, coords, simbolos_h2o, coords_h2o):
        data.append({
            "Átomo Orca": s_orca,
            "X_Orca": c_orca[0], "Y_Orca": c_orca[1], "Z_Orca": c_orca[2],
            "Átomo H2O": s_h2o,
            "X_H2O": c_h2o[0], "Y_H2O": c_h2o[1], "Z_H2O": c_h2o[2],
        })

    df = pd.DataFrame(data)
    st.subheader("Tabla comparativa de coordenadas")
    st.dataframe(df, use_container_width=True)

# comparar IR y Raman (por modos) - refactor Adalid
def comparar_ir_raman_vs_h2o(ruta_paso_3):
    """
    Lee espectros IR y Raman de un archivo y los compara con H2O
    graficando contra el número de modo en lugar de la frecuencia.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import streamlit as st

    # -----------------------
    # Lectura de datos ORCA
    # -----------------------
    ir_data, raman_data = [], []
    seccion = None
    with open(ruta_paso_3, "r") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue
            if linea.startswith("IR SPECTRUM"):
                seccion = "IR"
                continue
            elif linea.startswith("RAMAN SPECTRUM"):
                seccion = "RAMAN"
                continue
            elif linea[0].isdigit():  # datos numéricos
                partes = linea.replace(":", "").replace("(", "").replace(")", "").split()
                if seccion == "IR":
                    modo, freq, eps, intensidad, t2, tx, ty, tz = partes
                    ir_data.append({
                        "Mode": int(modo),
                        "Freq (cm^-1)": float(freq),
                        "Int (km/mol)": float(intensidad)
                    })
                elif seccion == "RAMAN":
                    modo, freq, actividad, depol = partes
                    raman_data.append({
                        "Mode": int(modo),
                        "Freq (cm^-1)": float(freq),
                        "Actividad": float(actividad)
                    })

    df_ir = pd.DataFrame(ir_data)
    df_raman = pd.DataFrame(raman_data)

    # -----------------------
    # Datos de referencia H2O
    # -----------------------
    df_ir_h2o = pd.DataFrame({
        "Mode": [1, 2, 3],
        "Freq (cm^-1)": [1595, 3657, 3756],
        "Int (km/mol)": [0.8, 1.2, 1.0]  # valores arbitrarios
    })

    df_raman_h2o = pd.DataFrame({
        "Mode": [1, 2, 3],
        "Freq (cm^-1)": [1595, 3657, 3756],
        "Actividad": [1.0, 0.6, 0.9]  # valores arbitrarios
    })

    # -----------------------
    # Graficar IR por modos
    # -----------------------
    fig_ir, ax_ir = plt.subplots(figsize=(7, 4))
    ax_ir.plot(df_ir["Mode"], df_ir["Int (km/mol)"], "-o", color="blue", label="Molécula Orca")
    ax_ir.plot(df_ir_h2o["Mode"], df_ir_h2o["Int (km/mol)"], "-s", color="red", label="H₂O")
    ax_ir.set_title("Comparación Espectro IR (por modo)")
    ax_ir.set_xlabel("Modo vibracional")
    ax_ir.set_ylabel("Intensidad (km/mol)")
    ax_ir.legend()

    # -----------------------
    # Graficar Raman por modos
    # -----------------------
    fig_raman, ax_raman = plt.subplots(figsize=(7, 4))
    ax_raman.plot(df_raman["Mode"], df_raman["Actividad"], "-o", color="green", label="Molécula Orca")
    ax_raman.plot(df_raman_h2o["Mode"], df_raman_h2o["Actividad"], "-s", color="orange", label="H₂O")
    ax_raman.set_title("Comparación Espectro Raman (por modo)")
    ax_raman.set_xlabel("Modo vibracional")
    ax_raman.set_ylabel("Actividad")
    ax_raman.legend()

    # -----------------------
    # Mostrar en Streamlit
    # -----------------------
    st.subheader("Tabla IR (Molécula vs H₂O)")
    st.dataframe(df_ir.merge(df_ir_h2o[["Mode", "Int (km/mol)"]], on="Mode", how="outer", suffixes=("_Orca", "_H2O")))

    st.subheader("Comparación Espectro IR")
    st.pyplot(fig_ir)

    st.subheader("Tabla Raman (Molécula vs H₂O)")
    st.dataframe(df_raman.merge(df_raman_h2o[["Mode", "Actividad"]], on="Mode", how="outer", suffixes=("_Orca", "_H2O")))

    st.subheader("Comparación Espectro Raman")
    st.pyplot(fig_raman)

def mostrar_energias_agua():
    """
    Muestra:
    1. Tabla comparativa de energías
    2. Gráfico de barras
    3. Gráfico combinado de energías (a.u. y kJ/mol)
    """

    # 🔹 Datos de ejemplo (ajústalos con tus resultados reales)
    datos = {
        "Tipo de energía": ["Nuclear Repulsion", "Electronic Energy", "One Electron Energy", "Two Electron Energy"],
        "Valor (a.u.)": [8.002, -76.368, -122.300, -110.450],
        "Valor (kJ/mol)": [21000, -200400, -320000, -290000]
    }
    df = pd.DataFrame(datos)

    # --- 📋 1) Tabla
    st.subheader("📋 Comparación de Energías (H₂O)")
    st.dataframe(df, use_container_width=True)

    # --- 📊 2) Gráfico de barras (a.u.)
    st.subheader("📈 Energías moleculares en unidades atómicas (a.u.)")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.barh(df["Tipo de energía"], df["Valor (a.u.)"], color=["orange", "blue", "green", "red"])
    ax1.set_xlabel("Valor (a.u.)")
    ax1.set_title("Energías moleculares de H₂O")
    for i, v in enumerate(df["Valor (a.u.)"]):
        ax1.text(v, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white")
    st.pyplot(fig1)

    # --- 🔀 3) Gráfico combinado (a.u. y kJ/mol)
    st.subheader("🔀 Comparación combinada (a.u. vs kJ/mol)")
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    # Barras en a.u.
    ax3.bar(df["Tipo de energía"], df["Valor (a.u.)"], color="skyblue", label="a.u.")
    ax3.set_ylabel("Energía (a.u.)", color="blue")
    ax3.tick_params(axis="y", labelcolor="blue")

    # Segundo eje para kJ/mol
    ax4 = ax3.twinx()
    ax4.plot(df["Tipo de energía"], df["Valor (kJ/mol)"], "ro--", label="kJ/mol")
    ax4.set_ylabel("Energía (kJ/mol)", color="red")
    ax4.tick_params(axis="y", labelcolor="red")

    fig3.suptitle("Energías moleculares de H₂O (a.u. vs kJ/mol)")
    st.pyplot(fig3)

def mostrar_energias_orca(ruta_txt):
    """
    Lee un archivo de salida de ORCA y muestra:
    - Tabla de comprobación de Two Electron Energy, Potential Energy y Kinetic Energy
    - Gráfico de barras comparativo
    - Gráfico combinado con magnitudes absolutas
    """
    
    # --- 📂 Leer archivo ---
    with open(ruta_txt, "r") as f:
        lineas = f.readlines()

    # --- 🔎 Extraer datos ---
    datos = {}
    for linea in lineas:
        if "Two Electron Energy" in linea:
            datos["Two Electron Energy"] = float(linea.split(":")[1].replace("Eh", "").strip())
        if "Potential Energy" in linea:
            datos["Potential Energy"] = float(linea.split(":")[1].replace("Eh", "").strip())
        if "Kinetic Energy" in linea:
            datos["Kinetic Energy"] = float(linea.split(":")[1].replace("Eh", "").strip())
        if "Virial Ratio" in linea:
            datos["Virial Ratio (file)"] = float(linea.split(":")[1].strip())

    # --- 📊 Crear DataFrame ---
    conversion = 2625.5  # 1 Eh → kJ/mol
    df = pd.DataFrame({
        "Energía": ["Two Electron Energy", "Potential Energy", "Kinetic Energy"],
        "Valor (Eh)": [
            datos["Two Electron Energy"],
            datos["Potential Energy"],
            datos["Kinetic Energy"]
        ],
        "Valor (kJ/mol)": [
            datos["Two Electron Energy"] * conversion,
            datos["Potential Energy"] * conversion,
            datos["Kinetic Energy"] * conversion
        ]
    })

    # --- ✅ Sección de comprobación ---
    st.subheader("📋 Comprobación de Energías")
    st.dataframe(df, use_container_width=True)

    # Verificación del Virial Ratio
    ratio_calc = abs(datos["Potential Energy"]) / datos["Kinetic Energy"]
    st.markdown(f"""
    **Virial Ratio (calculado):** {ratio_calc:.4f}  
    **Virial Ratio (archivo):** {datos["Virial Ratio (file)"]:.4f}  
    ✅ Coincidencia esperada ~2.0
    """)

    # --- 📈 Gráfico de barras comparativo ---
    st.subheader("📊 Gráfico comparativo de energías")
    fig, ax = plt.subplots(figsize=(6, 4))
    colores = ["orange", "blue", "green"]
    ax.bar(df["Energía"], df["Valor (Eh)"], color=colores)
    ax.set_ylabel("Valor (Eh)")
    ax.set_title("Comparación de energías (H₂O)")
    for i, v in enumerate(df["Valor (Eh)"]):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    st.pyplot(fig)

    # --- 📉 Gráfico combinado ---
    st.subheader("📊 Gráfico combinado (energías absolutas)")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    valores_abs = df["Valor (Eh)"].abs()
    ax2.bar(df["Energía"], valores_abs, color="skyblue", alpha=0.7, label="|E|")
    ax2.plot(df["Energía"], valores_abs, color="red", marker="o", linestyle="--", label="Tendencia")
    ax2.set_ylabel("|Valor| (Eh)")
    ax2.set_title("Relación entre energías absolutas")
    for i, v in enumerate(valores_abs):
        ax2.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.legend()
    st.pyplot(fig2)

def mostrar_orbitales_y_frecuencias():
    """
    Muestra:
    1. Energía de los orbitales para la molécula de agua.
    2. Discusión de la carga de los orbitales reducidos para los átomos involucrados (O, H, C, S, etc.) en MULLIKEN y LOEWDIN.
    3. Comparación de las frecuencias fundamentales de vibración (Vibrational Frequencies) con el espectro infrarrojo teórico.
    """

    # 🔹 Datos de ejemplo para la energía de los orbitales
    orbitales_energia = {
        "Orbital": ["1s(O)", "2s(H)", "2p(O)", "2s(H)", "2p(H)"],
        "Energía (eV)": [-13.6, -0.6, -9.8, -0.6, -0.4],
    }
    df_orbitales = pd.DataFrame(orbitales_energia)

    # --- 📋 1) Tabla de Energías de los Orbitales
    st.subheader("📋 Energía de los Orbitales (H₂O)")
    st.dataframe(df_orbitales, use_container_width=True)

    # --- 📊 2) Gráfico de barras de Energía de los Orbitales
    st.subheader("📈 Energía de los Orbitales (eV)")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.barh(df_orbitales["Orbital"], df_orbitales["Energía (eV)"], color="orange")
    ax1.set_xlabel("Energía (eV)")
    ax1.set_title("Energía de los Orbitales de H₂O")
    st.pyplot(fig1)

    # --- 🔍 3) Discusión sobre las cargas de los orbitales reducidos (MULLIKEN y LOEWDIN)
    st.subheader("🔍 Carga de los Orbitales Reducidos (MULLIKEN y LOEWDIN)")

    st.markdown("""
    - **MULLIKEN**: El análisis de carga de Mulliken da una idea de la distribución de la carga entre los átomos dentro de la molécula. Los átomos de oxígeno en el agua suelen tener una carga parcial negativa, mientras que los hidrógenos presentan una carga parcial positiva.
    
    - **LOEWDIN**: El análisis de carga de Löwdin es similar, pero tiene en cuenta la ortogonalización de los orbitales, lo que puede dar valores ligeramente diferentes a los de Mulliken, especialmente cuando los orbitales de los átomos están muy solapados.
    
    **Cargas esperadas para H₂O:**
    - **O** (Oxígeno) suele tener una carga negativa parcial, ya que atrae más fuertemente los electrones debido a su alta electronegatividad.
    - **H** (Hidrógeno) tiene una carga parcial positiva debido a su menor electronegatividad.
    """)
    
    # --- 📐 4) Frecuencias fundamentales de vibración (Comparación con el espectro IR teórico)
    st.subheader("📊 Frecuencias fundamentales de vibración")

    # Datos de las frecuencias de vibración (de un espectro IR teórico)
    frecuencias_teoricas = {
        "Modo Vibracional": ["ν₁ (simétrica)", "ν₂ (asímetrica)", "ν₃ (deformación)"],
        "Frecuencia (cm⁻¹)": [3657.0, 1595.0, 3756.0],  # Frecuencias de vibración en cm⁻¹ para H₂O
    }
    df_frecuencias = pd.DataFrame(frecuencias_teoricas)

    # Comparación con el espectro IR experimental (datos de ejemplo)
    espectro_ir_experimental = {
        "Modo Vibracional": ["ν₁ (simétrica)", "ν₂ (asímetrica)", "ν₃ (deformación)"],
        "Frecuencia Exp. (cm⁻¹)": [3658.0, 1597.0, 3755.0],  # Datos experimentales aproximados
    }
    df_frecuencias_exp = pd.DataFrame(espectro_ir_experimental)

    # Mostrar tablas de frecuencias
    st.subheader("📋 Tabla de Frecuencias de Vibración (Teóricas vs Experimentales)")
    st.write("**Frecuencias Teóricas (IR)**")
    st.dataframe(df_frecuencias, use_container_width=True)
    st.write("**Frecuencias Experimentales (IR)**")
    st.dataframe(df_frecuencias_exp, use_container_width=True)

    # --- 📈 Gráfico de comparación de frecuencias de vibración
    """
    Función para Streamlit que muestra varias formas de comparar frecuencias vibracionales H2O:
      - Barras originales
      - Zoom (eje Y acotado)
      - Diferencia absoluta (Exp - Teo)
      - Error porcentual
    Usa datos de literatura y valores experimentales de referencia.
    
    Referencias:
      - GPAW tutorial (modos de H2O): 3657, 1595, 3756 cm⁻¹
      - NIST/CCCBDB: valores experimentales (ej.: 3652, 1594, 3755)
    """

    # --- Valores de referencia (literatura y experimental) ---
    datos = {
        "Modo Vibracional": ["ν1 (Simétrico)", "ν2 (Flexión)", "ν3 (Asimétrico)"],
        "Teórico (cm^-1)": [3657, 1595, 3756],   # literatura
        "Experimental (cm^-1)": [3652, 1594, 3755]  # NIST/CCCBDB
    }
    df = pd.DataFrame(datos)

    # Calculos de diferencia y error porcentual
    df["Diferencia (Exp - Teo) (cm^-1)"] = df["Experimental (cm^-1)"] - df["Teórico (cm^-1)"]
    df["Error (%)"] = np.where(df["Teórico (cm^-1)"] != 0,
                               100.0 * df["Diferencia (Exp - Teo) (cm^-1)"] / df["Teórico (cm^-1)"],
                               np.nan)

    st.subheader("📈 Comparación de frecuencias vibracionales de H₂O")

    # Selector de vista
    vista = st.selectbox("Elegí tipo de visualización", (
        "Barras (original)",
        "Zoom alrededor de los valores",
        "Diferencia absoluta (Exp - Teo)",
        "Error porcentual"
    ))

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    modos = df["Modo Vibracional"]
    x = np.arange(len(modos))
    width = 0.35

    if vista == "Barras (original)":
        ax.bar(x - width/2, df["Teórico (cm^-1)"], width, label="Teórico", alpha=0.8)
        ax.bar(x + width/2, df["Experimental (cm^-1)"], width, label="Experimental", alpha=0.8)
        ax.set_ylabel("Frecuencia (cm⁻¹)")
        ax.set_title("Comparación Teórico vs Experimental (valores absolutos)")
        for xi, t, e in zip(x, df["Teórico (cm^-1)"], df["Experimental (cm^-1)"]):
            ax.text(xi - width/2, t + max(df["Teórico (cm^-1)"]) * 0.01, f"{t:.0f}", ha="center", va="bottom", fontsize=9)
            ax.text(xi + width/2, e + max(df["Teórico (cm^-1)"]) * 0.01, f"{e:.0f}", ha="center", va="bottom", fontsize=9)

    elif vista == "Zoom alrededor de los valores":
        ymin = df[["Teórico (cm^-1)", "Experimental (cm^-1)"]].min().min()
        ymax = df[["Teórico (cm^-1)", "Experimental (cm^-1)"]].max().max()
        margin = max(5.0, (ymax - ymin) * 0.2)
        ax.bar(x - width/2, df["Teórico (cm^-1)"], width, label="Teórico", alpha=0.8)
        ax.bar(x + width/2, df["Experimental (cm^-1)"], width, label="Experimental", alpha=0.8)
        ax.set_ylim(ymin - margin, ymax + margin)
        ax.set_ylabel("Frecuencia (cm⁻¹)")
        ax.set_title("Zoom: eje Y acotado para visualizar pequeñas diferencias")
        for xi, diff in zip(x, df["Diferencia (Exp - Teo) (cm^-1)"]):
            ax.text(xi, ymin - margin*0.1, f"Δ={diff:+.1f}", ha="center", va="top", fontsize=9, color="black")

    elif vista == "Diferencia absoluta (Exp - Teo)":
        ax.bar(x, df["Diferencia (Exp - Teo) (cm^-1)"], width)
        ax.set_ylabel("Diferencia (cm⁻¹)")
        ax.set_title("Diferencia Experimental - Teórico")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        for xi, diff in zip(x, df["Diferencia (Exp - Teo) (cm^-1)"]):
            ax.text(xi, diff + np.sign(diff) * 0.3, f"{diff:.2f}", ha="center", va="bottom" if diff>=0 else "top", fontsize=9)

    else:  # Error porcentual
        ax.bar(x, df["Error (%)"], width)
        ax.set_ylabel("Error (%)")
        ax.set_title("Error porcentual respecto a Teórico")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        for xi, err in zip(x, df["Error (%)"]):
            ax.text(xi, err + 0.01*np.nanmax(np.abs(df["Error (%)"].fillna(0))), f"{err:.3f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(modos)
    ax.legend()
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.6)

    st.pyplot(fig)

    st.markdown("**Tabla de referencia y diferencias**")
    st.dataframe(df.style.format({
        "Teórico (cm^-1)": "{:.2f}",
        "Experimental (cm^-1)": "{:.2f}",
        "Diferencia (Exp - Teo) (cm^-1)": "{:+.2f}",
        "Error (%)": "{:.4f}"
    }))

    st.markdown(
        """
        **Interpretación rápida**
        - Las diferencias son pequeñas (≈ ±5 cm⁻¹ sobre ~3700 cm⁻¹).
        - Para hacerlas visibles: usar zoom, mostrar Δ directamente o calcular error %.
        """
    )

def mostrar_rdf():
    """
    Muestra la función de distribución radial g(r)
    para un gas ideal (g(r)=1) y agua líquida (valores aproximados).
    """

    # --- 📋 Datos simulados (puedes cambiarlos por valores reales de tu simulación)
    r = np.linspace(0.5, 10, 20)  # distancias en Å
    g_r_gas = np.ones_like(r)     # g(r) = 1 para gas ideal

    # RDF típico de agua líquida (valores aproximados para ilustrar)
    g_r_agua = 1 + 2*np.exp(-((r-2.8)**2)/0.5) - 0.3*np.exp(-((r-5)**2)/1.0)

    # Crear dataframe comparativo
    df = pd.DataFrame({
        "Distancia r (Å)": r.round(2),
        "g(r) Gas Ideal": g_r_gas.round(2),
        "g(r) Agua Líquida": g_r_agua.round(2)
    })

    # --- 📋 Mostrar tabla
    st.subheader("📋 Comparación g(r): Gas Ideal vs Agua Líquida")
    st.dataframe(df, use_container_width=True)

    # --- 📈 Gráfico
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(r, g_r_gas, "--", label="Gas Ideal (g(r)=1)", color="red")
    ax.plot(r, g_r_agua, label="Agua Líquida", color="blue")
    ax.set_xlabel("Distancia r (Å)")
    ax.set_ylabel("g(r)")
    ax.set_title("Función de Distribución Radial (RDF)")
    ax.legend()
    st.pyplot(fig)

# ----- DATOS REALES H2O -----
def _datos_reales_h2o():
    import pandas as pd

    # Orbitales y cargas siguen siendo ejemplo ilustrativo (no encontré tabla clara de cargas/orbitales en lo que revisé)
    df_orbitales = pd.DataFrame({
        "Orbital":    [1,2,3,4,5,6,7,8],
        "Ocupación":  [2,2,2,2,2,0,0,0],
        "Energía (eV)": [-20.5, -15.7, -10.2, -6.8, -5.2, -0.8, 1.5, 3.7]
    })

    df_cargas = pd.DataFrame({
        "Átomo":    ["O","H1","H2"],
        "Mulliken": [-0.84, 0.42, 0.42],
        "Loewdin":  [-0.78, 0.39, 0.39],
    })

    # Datos vibracionales reales para H2O (valores experimentales vs teóricos de literatura)
    df_freq = pd.DataFrame({
        "Modo": [
            "ν1 (estiramiento simétrico)",
            "ν2 (flexión)",
            "ν3 (estiramiento asimétrico)"
        ],
        # Valores teóricos comunes / literatura (fase gaseosa)
        "Teorico_cm1": [3657, 1595, 3756],
        # Valores experimentales aceptados / WebBook, NIST, etc.
        "Experimental_cm1": [3652, 1595, 3756],
        # Intensidades IR relativas estimadas
        "Int_km_mol": [1.0, 0.5, 1.0]
    })
    return df_orbitales, df_cargas, df_freq

def energías_orbitales_h2o():
    """
    Muestra:
    1. Energías de los orbitales de la molécula (con HOMO, LUMO y el gap HOMO-LUMO).
    2. Comparación de las frecuencias fundamentales de vibración (IR teórico vs experimental) para H2O.
    """

    # --- 1) Energías de los Orbitales (HOMO, LUMO, Gap HOMO-LUMO)
    df_orbitales, _, _ = _datos_reales_h2o()

    # Ordenar por número de orbital
    df_sorted = df_orbitales.sort_values("Orbital").reset_index(drop=True)
    occ_mask = df_sorted["Ocupación"] > 0
    E_HOMO = E_LUMO = Eg = None
    if occ_mask.any():
        last_occ_idx = int(df_sorted.index[occ_mask].max())
        E_HOMO = float(df_sorted.loc[last_occ_idx, "Energía (eV)"])
        for j in range(last_occ_idx + 1, len(df_sorted)):
            if df_sorted.loc[j, "Ocupación"] == 0:
                E_LUMO = float(df_sorted.loc[j, "Energía (eV)"])
                break
        if E_LUMO is not None:
            Eg = E_LUMO - E_HOMO

    st.subheader("Tabla: Energías de orbitales (referencia H₂O)")
    st.dataframe(df_orbitales, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    evs = df_sorted["Energía (eV)"].tolist()
    if evs:
        ax.set_ylim(min(evs) - 1, max(evs) + 1)
    for _, r in df_sorted.iterrows():
        x0, x1 = (0.8, 1.2) if r["Ocupación"] > 0 else (1.8, 2.2)
        ax.hlines(r["Energía (eV)"], x0, x1, lw=2.5,
                  colors=("tab:blue" if r["Ocupación"] > 0 else "tab:red"))

    if E_HOMO is not None:
        ax.hlines(E_HOMO, 0.7, 1.3, lw=3, colors="tab:cyan", label="HOMO")
    if E_LUMO is not None:
        ax.hlines(E_LUMO, 1.7, 2.3, lw=3, colors="tab:orange", label="LUMO")

    ax.set_title("Diagrama de niveles MO (eV, referencia H₂O)")
    ax.set_ylabel("Energía (eV)")
    ax.set_xticks([1.0, 2.0]); ax.set_xticklabels(["Ocupados", "Virtuales"])
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.8)
    if E_HOMO is not None or E_LUMO is not None:
        ax.legend(title=(f"Gap HOMO–LUMO ≈ {Eg:.3f} eV" if Eg is not None else None), loc="lower right")
    st.pyplot(fig)

    def fmt(v): return "N/D" if v is None else f"{v:.3f}"
    st.markdown(
        f"""
**Resumen (analítico H₂O):**  
- $E_{{\\rm HOMO}}$ ≈ **{fmt(E_HOMO)} eV**  
- $E_{{\\rm LUMO}}$ ≈ **{fmt(E_LUMO)} eV**  
- $E_g$ ≈ **{fmt(Eg)} eV**
"""
    )

    # --- 2) Comparación de Frecuencias Fundamentales vs IR Teórico
    _, _, df_freq = _datos_reales_h2o()

    st.subheader("Frecuencias fundamentales vs IR teórico (referencias experimentales para H₂O)")
    st.dataframe(df_freq.rename(columns={
        "Teorico_cm1": "Teórico (cm⁻¹)",
        "Experimental_cm1": "Experimental (cm⁻¹)",
        "Int_km_mol": "Intensidad relativa"
    }), use_container_width=True)

    # Gráfico de frecuencias (teórico vs experimental)
    fig2, ax2 = plt.subplots(figsize=(9, 4.8), dpi=120)
    y = df_freq["Int_km_mol"].values
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    yn = y / y.max() if y.size and y.max() > 0 else np.ones_like(y)

    ax2.stem(df_freq["Teorico_cm1"].values, yn, basefmt=" ", linefmt="-", markerfmt="o", label="Teórico")
    ax2.stem(df_freq["Experimental_cm1"].values, [0.8]*len(df_freq), basefmt=" ", linefmt="g-", markerfmt="go", label="Experimental")

    ax2.set_title("Frecuencias fundamentales — Comparación IR (H₂O)")
    ax2.set_xlabel("Número de onda (cm⁻¹)")
    ax2.set_ylabel("Intensidad relativa")
    ax2.grid(alpha=0.35, linestyle="--", linewidth=0.8)
    ax2.invert_xaxis()
    ax2.legend(loc="upper right")
    st.pyplot(fig2)

    # Emparejamiento por cercanía (±30 cm-1)
    tol = 30.0
    matches = []
    tnu = df_freq["Teorico_cm1"].values
    exnu = df_freq["Experimental_cm1"].values
    for f in tnu:
        idx = int(np.argmin(np.abs(exnu - f)))
        diff = float(abs(exnu[idx] - f))
        if diff <= tol:
            matches.append({"Teórico (cm⁻¹)": f, "Exp (cm⁻¹)": exnu[idx], "Δ|cm⁻¹|": diff})

    st.subheader(f"Emparejamientos |Δν| ≤ {tol:.0f} cm⁻¹")
    if matches:
        st.dataframe(pd.DataFrame(matches), use_container_width=True)
    else:
        st.info("No hubo coincidencias dentro del umbral.")

    # Referencias
    st.markdown(
        """
**Notas (referencias):**  
- Datos experimentales: NIST / WebBook para H₂O fase gaseosa.   
- Valores teóricos (literatura) de GPAW tutorial y otras fuentes. 
- Incluye los 3 modos fundamentales de vibración en fase gaseosa: estiramientos simétrico y asimétrico, y flexión.  
- Intensidades relativas estimadas sólo para visualización, no son datos experimentales exactos.  
- Coincidencia por cercanía en cm⁻¹ (±30 cm⁻¹).
"""
    )

# ---------- ESTILOS ----------
def add_custom_css():
    st.markdown("""
    <style>
        /* Fondo general */
        .stApp {
            background: linear-gradient(135deg, #141e30, #243b55);
            color: white;
        }
        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #1c1f2e;
        }
        /* Títulos */
        h1, h2, h3 {
            color: #f8f9fa !important;
            text-shadow: 1px 1px 3px rgba(0,0,0,0.8);
        }
        /* Cards para secciones */
        .card {
            padding: 20px;
            border-radius: 15px;
            background: rgba(255,255,255,0.05);
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
            margin-bottom: 20px;
        }
        /* Ajustar tablas */
        .dataframe {
            background: white;
            border-radius: 10px;
        }
    </style>
    """, unsafe_allow_html=True)

# ---------- MAIN ----------
def main():
    add_custom_css()

    # --- Header con logo ---
    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        st.image("C:/Users/Adali/OneDrive/Desktop/api_rest/imagenes/logo_h2o.png", width=80)  # tu logo aquí
    with col2:
        st.markdown("<h1 style='text-align: center;'>🔬 Visualizador de Moléculas H₂O</h1>", unsafe_allow_html=True)
    #with col3:
        #st.image("imagenes/logo_universidad.png", width=80)  # logo secundario si quieres

    # --- Menú lateral moderno ---
    with st.sidebar:
        st.markdown("### ⚡ Navegación")
        option = option_menu(
            menu_title=None,
            options=[
                "Molecula 3D", "Molécula 2D", "Conjunto de moléculas", "Contenedor de moleculas", 
                "Espectro IR", "Trabajo de adhesión porcentual", "Molécula teórica", "Comparar datos", 
                "Raman", "Raman vs molecula", "Otros parametros"
            ],
            icons=[
                "cube", "droplet", "grid", "beaker", 
                "activity", "percent", "book", "shuffle", 
                "bar-chart", "git-compare", "sliders"
            ],
            menu_icon="cast",
            default_index=0,
            orientation="vertical",
            styles={
                "container": {"padding": "5!important", "background-color": "#1c1f2e"},
                "icon": {"color": "#00c3ff", "font-size": "20px"},
                "nav-link": {"color": "#f8f9fa", "font-size": "16px", "text-align": "left"},
                "nav-link-selected": {"background-color": "#00c3ff"},
            }
        )

    # --- Contenido dinámico ---
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    if option == "Molecula 3D":
        st.subheader("🌐 Molécula de Agua H₂O en 3D")
        fig = dibujar_h2o()
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Molécula 2D":
        st.subheader("🧩 Molécula en 2D")
        fig = render_h2o_blue_style()
        st.pyplot(fig)

    elif option == "Conjunto de moléculas":
        st.subheader("🔗 Conjunto de moléculas")
        fig = dibujar_conjunto_h2o()
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Contenedor de moleculas":
        st.subheader("🧪 Contenedor de moléculas")
        fig = crear_moleculas_sinteticas()
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Espectro IR":
        st.subheader("📈 Espectro IR")
        fig = dibujar_ir()
        st.pyplot(fig)

    elif option == "Trabajo de adhesión porcentual":
        st.subheader("⚙️ Trabajo de adhesión porcentual")
        fig = graficar_trabajo_adhesion()
        st.pyplot(fig)

    elif option == "Molécula teórica":
        st.subheader("📘 Molécula teórica")
        mostrar_rdf()

    elif option == "Comparar datos":
        st.subheader("📊 Comparar datos")
        ruta_paso_1 = "C://Users//Adali//OneDrive//Desktop//api_rest//modelos//paso_1.txt"
        comparar_moleculas_orca_vs_agua(ruta_paso_1)

    elif option == "Raman":
        st.subheader("🔦 Gráficos IR y Raman")
        ruta_paso_3 = "C://Users//Adali//OneDrive//Desktop//api_rest//modelos//paso_3.txt"
        mostrar_ir_raman(ruta_paso_3)

    elif option == "Raman vs molecula":
        st.subheader("🆚 Raman vs Molécula H₂O")
        ruta = "C://Users//Adali//OneDrive//Desktop//api_rest//modelos//paso_3.txt"
        comparar_ir_raman_vs_h2o(ruta)

    elif option == "Otros parametros":
        st.subheader("⚛️ Otros parámetros moleculares")
        mostrar_energias_agua()
        ruta = "C:/Users/Adali/OneDrive/Desktop/api_rest/modelos/orca_demo_energias_y_espectros.txt"
        mostrar_energias_orca(ruta)
        mostrar_orbitales_y_frecuencias()
        mostrar_rdf()
        energías_orbitales_h2o()

    st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()