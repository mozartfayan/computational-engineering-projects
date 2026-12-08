"""
===============================================================================
ATIVIDADE COMPUTACIONAL #2 - CONDUÇÃO DE CALOR 2D EM REGIME PERMANENTE
===============================================================================
Programa em Python para a solução numérica pelo Método dos Volumes Finitos (MVF)
utilizando a malha 2D com algoritmo de varredura alternada ADI (Line-by-Line TDMA).

Parâmetros do Problema:
  - Dimensões da Placa: Lx = 1,0 m, Ly = 0,5 m, Espessura ez = 0,02 m
  - Condutividade Térmica: k = 1,2 kW/(m·K) = 1200 W/(m·K)
  - Fronteira Norte (y = Ly): Temperatura prescrita T_norte = 100 °C (Dirichlet)
  - Fronteira Oeste (x = 0): Fluxo prescrito q" = 500 kW/m² = 500.000 W/m² (Neumann)
  - Fronteiras Sul (y = 0) e Leste (x = Lx): Isoladas termicamente (q" = 0, Neumann)
  - Malha Computacional: 10 x 5 Volumes de Controle Internos
===============================================================================
"""

import os
import numpy as np
import matplotlib
# Configuração para execução interativa no VS Code ou salva em arquivo
# Descomente a linha abaixo caso esteja rodando em servidor sem tela:
# matplotlib.use('Agg')
import matplotlib.pyplot as plt


def tdma_solver(a, d, c, b):
    """
    Algoritmo da Matriz Tridiagonal (TDMA / Thomas) para sistemas tridiagonais 1D.
    a: subdiagonal, d: diagonal principal, c: superdiagonal, b: termo do lado direito.
    """
    k_len = len(d)
    c_star = np.zeros(k_len)
    b_star = np.zeros(k_len)
    
    # 1. Varredura Direta (Forward Sweep)
    c_star[0] = c[0] / d[0]
    b_star[0] = b[0] / d[0]
    for i in range(1, k_len):
        denom = d[i] - a[i] * c_star[i-1]
        if i < k_len - 1:
            c_star[i] = c[i] / denom
        b_star[i] = (b[i] - a[i] * b_star[i-1]) / denom
        
    # 2. Substituição Regressiva (Back Substitution)
    x = np.zeros(k_len)
    x[-1] = b_star[-1]
    for i in range(k_len - 2, -1, -1):
        x[i] = b_star[i] - c_star[i] * x[i+1]
        
    return x


def resolver_atividade_computacional_2(Nx=10, Ny=5, tol=1e-8, max_iter=5000):
    """
    Solução numérica pelo Método dos Volumes Finitos (MVF) 2D com TDMA linha a linha.
    """
    # Geometria e Propriedades
    Lx = 1.0        # m (largura)
    Ly = 0.5        # m (altura)
    ez = 0.02       # m (espessura)
    k = 1200.0      # W/(m·K)
    q_flux = 500000.0 # W/m²
    T_norte = 100.0   # °C

    # Dimensões incluindo contornos fictícios
    N = Nx + 2
    M = Ny + 2

    dx = Lx / Nx
    dy = Ly / Ny

    # Áreas das faces dos volumes
    Aw = dy * ez
    Ae = dy * ez
    As = dx * ez
    An = dx * ez

    # Coeficientes difusivos internos
    aE_val = k * Ae / dx
    aW_val = k * Aw / dx
    aN_val = k * An / dy
    aS_val = k * As / dy

    # Inicialização dos coeficientes e temperaturas
    aW = np.full((N, M), aW_val)
    aE = np.full((N, M), aE_val)
    aS = np.full((N, M), aS_val)
    aN = np.full((N, M), aN_val)
    sC = np.zeros((N, M))
    sP = np.zeros((N, M))
    aP = np.zeros((N, M))
    T = np.full((N, M), 100.0)

    # Subrotina de Coeficientes de Contorno (Apêndice A):
    # 1. Oeste (i = 2 em 1-based, index 1 em 0-based): Fluxo prescrito q"
    for j in range(1, M-1):
        sC[1, j] += q_flux * Aw
        aW[1, j] = 0.0

    # 2. Leste (i = N-1 em 1-based, index N-2 em 0-based): Isolado
    for j in range(1, M-1):
        aE[N-2, j] = 0.0

    # 3. Sul (j = 2 em 1-based, index 1 em 0-based): Isolado
    for i in range(1, N-1):
        aS[i, 1] = 0.0

    # 4. Norte (j = M-1 em 1-based, index M-2 em 0-based): Temperatura Prescrita
    for i in range(1, N-1):
        sC[i, M-2] += aN_val * T_norte
        sP[i, M-2] -= aN_val
        aN[i, M-2] = 0.0

    # Coeficiente aP = aW + aE + aS + aN - sP
    for i in range(1, N-1):
        for j in range(1, M-1):
            aP[i, j] = aW[i, j] + aE[i, j] + aS[i, j] + aN[i, j] - sP[i, j]

    # Iterações ADI (Varredura Alternada Horizontal / Vertical com TDMA)
    iter_count = 0
    for iter_count in range(1, max_iter + 1):
        T_old = T.copy()

        # Varredura Horizontal (j de 2 a M-1)
        for j in range(1, M-1):
            size = N - 2
            sub_a = np.zeros(size)
            diag_d = np.zeros(size)
            super_c = np.zeros(size)
            rhs_b = np.zeros(size)
            for idx, i in enumerate(range(1, N-1)):
                sub_a[idx] = -aW[i, j]
                diag_d[idx] = aP[i, j]
                super_c[idx] = -aE[i, j]
                rhs_b[idx] = aS[i, j] * T[i, j-1] + aN[i, j] * T[i, j+1] + sC[i, j]
            phi = tdma_solver(sub_a, diag_d, super_c, rhs_b)
            for idx, i in enumerate(range(1, N-1)):
                T[i, j] = phi[idx]

        # Varredura Vertical (i de 2 a N-1)
        for i in range(1, N-1):
            size = M - 2
            sub_a = np.zeros(size)
            diag_d = np.zeros(size)
            super_c = np.zeros(size)
            rhs_b = np.zeros(size)
            for idx, j in enumerate(range(1, M-1)):
                sub_a[idx] = -aS[i, j]
                diag_d[idx] = aP[i, j]
                super_c[idx] = -aN[i, j]
                rhs_b[idx] = aW[i, j] * T[i-1, j] + aE[i, j] * T[i+1, j] + sC[i, j]
            phi = tdma_solver(sub_a, diag_d, super_c, rhs_b)
            for idx, j in enumerate(range(1, M-1)):
                T[i, j] = phi[idx]

        # Atualização das Condições de Contorno nos nós de contorno
        T[:, M-1] = T_norte
        for j in range(1, M-1):
            T[0, j] = q_flux * (dx / 2.0) / k + T[1, j]
            T[N-1, j] = T[N-2, j]
        for i in range(0, N):
            T[i, 0] = T[i, 1]

        # Critério de convergência
        residuos = np.max(np.abs(T - T_old))
        if residuos < tol:
            break

    # Coordenadas nodais
    x_nodes = np.array([(i - 0.5) * dx for i in range(1, Nx+1)])
    y_nodes = np.array([(j - 0.5) * dy for j in range(1, Ny+1)])
    T_matrix = T[1:N-1, 1:M-1].T  # matriz (Ny, Nx)

    return x_nodes, y_nodes, T_matrix, iter_count, aW_val, aE_val, aS_val, aN_val, aP[1,1], dx, dy


def gerar_graficos_atividade2(x_nodes, y_nodes, T_matrix):
    """
    Gera e salva o campo térmico 2D (isotermas) e os perfis horizontais de temperatura.
    """
    Lx, Ly = 1.0, 0.5
    X, Y = np.meshgrid(x_nodes, y_nodes)

    # 1. Campo de Temperatura 2D
    fig1, ax1 = plt.subplots(figsize=(6.5, 4.5), dpi=100)
    cf = ax1.contourf(X, Y, T_matrix, levels=15, cmap='plasma', alpha=0.9)
    cbar = fig1.colorbar(cf, ax=ax1, pad=0.03)
    cbar.set_label('Temperatura [°C]', fontsize=10, fontweight='bold')
    
    cl = ax1.contour(X, Y, T_matrix, levels=8, colors='black', linewidths=0.8, alpha=0.7)
    ax1.clabel(cl, inline=True, fontsize=8, fmt='%.1f °C')

    ax1.set_xlabel('Coordenada x [m]', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Coordenada y [m]', fontsize=10, fontweight='bold')
    ax1.set_title('Distribuição 2D de Temperatura na Placa', fontsize=11, fontweight='bold', pad=10)
    ax1.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig('campo_temperatura_2d.png', dpi=200, bbox_inches='tight')

    # 2. Perfis Horizontais T(x) por linha y
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.5), dpi=100)
    colors_y = ['#d55e00', '#e69f00', '#009e73', '#0072b2', '#cc79a7']
    for j_idx in range(len(y_nodes)):
        ax2.plot(x_nodes, T_matrix[j_idx, :], 'o-', color=colors_y[j_idx], linewidth=1.8, markersize=4,
                 label=f'y = {y_nodes[j_idx]:.2f} m')

    ax2.set_xlabel('Posição x [m]', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Temperatura [°C]', fontsize=10, fontweight='bold')
    ax2.set_title('Perfis Horizontais de Temperatura T(x)', fontsize=11, fontweight='bold', pad=10)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper right', fontsize=9, framealpha=0.95)

    plt.tight_layout()
    plt.savefig('perfis_temperatura_linhas_x.png', dpi=200, bbox_inches='tight')
    
    # Exibe as janelas interativas caso não esteja rodando em modo headless
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    Nx, Ny = 10, 5
    x_nodes, y_nodes, T_matrix, iters, aW_val, aE_val, aS_val, aN_val, aP_val, dx, dy = resolver_atividade_computacional_2(Nx, Ny)

    print("=" * 80)
    print("ATIVIDADE COMPUTACIONAL #2 - CAMPO DE TEMPERATURA 2D (MVF)")
    print("=" * 80)
    print(f"Grade Computacional: {Nx} x {Ny} Volumes de Controle | dx = {dx:.4f} m | dy = {dy:.4f} m")
    print(f"Coeficientes Difusivos Internos: aW = aE = {aW_val:.2f} W/K | aS = aN = {aN_val:.2f} W/K")
    print(f"Coeficiente Nodal Principal aP (interno): {aP_val:.2f} W/K")
    print(f"Convergência Atingida em {iters} Iterações (Varredura ADI com TDMA).\n")

    print("Matriz de Temperatura nos Pontos Nodais (°C) [j=5 (Norte) até j=1 (Sul)]:")
    print("-" * 80)
    header = "y [m] | " + " ".join([f"x={x:.2f}m" for x in x_nodes])
    print(header)
    print("-" * 80)
    for j in range(Ny - 1, -1, -1):
        row_str = " ".join([f"{T_matrix[j, i]:7.2f}" for i in range(Nx)])
        print(f"{y_nodes[j]:.2f}m | {row_str}")
    print("=" * 80)

    gerar_graficos_atividade2(x_nodes, y_nodes, T_matrix)
