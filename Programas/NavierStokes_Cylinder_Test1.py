#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 21:13:17 2026

@author: lafb
"""

from fenics import *
from mshr import *
from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
import time

timeInit = time.time();

T = 1.0                 # Tiempo final
num_steps = 1000        # Saltos de tiempo dentro de los 5.0s
dt = T / num_steps      # tiempo de los saltos
mu = 0.055              # Dinamica de viscocidad
rho = 0.5                # Densidad
NED= 64                  # Numero de divisiones en malla

# ******************
# CREAR DE MALLA
# *****************
timeCreationMesh_1 = time.time();

channel = Rectangle(Point(0, 0), Point(2.2, 0.41))
cylinder = Circle(Point(0.2, 0.2), 0.05)

# Agrega mas cylinder
# MURALLA 1 - WALL 1
cylinder1 = Circle(Point(0.7, 0.1), 0.035)
cylinder2 = Circle(Point(0.7, 0.3), 0.035)
cylinder3 = Circle(Point(0.7, 0.2), 0.035)
wall_1 = cylinder1 + cylinder2 + cylinder3

# MURALLA 2 - WALL 2
cylinder4 = Circle(Point(1.3, 0.05), 0.02)
cylinder5 = Circle(Point(1.4, 0.15), 0.02)
cylinder6 = Circle(Point(1.5, 0.2), 0.02)
cylinder7 = Circle(Point(1.4, 0.25), 0.02)
cylinder8 = Circle(Point(1.3, 0.35), 0.02)
wall_2 = cylinder4 + cylinder5 + cylinder6 + cylinder7 + cylinder8

domain = channel - cylinder - wall_1 - wall_2
mesh = generate_mesh(domain, 64)

timeCreationMesh_2 = time.time();

# Grafica de malla
plt.figure()
plot(mesh,title="MALLA")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# ******************
# ELEMENTO FINITO
# *****************
timeDefinitionAndProcess = time.time();

# Funciones de espacio
V = VectorFunctionSpace(mesh, "P", 2)
Q = FunctionSpace(mesh, "P", 1)

# Funciones Base
u = TrialFunction(V)
p = TrialFunction(Q)

# Funciones de Peso
v = TestFunction(V)
q = TestFunction(Q)

# ---> Funciones de frontera 
inflow = "near(x[0], 0)"
outflow = "near(x[0], 2.2)"
walls = "near(x[1], 0) || near(x[1], 0.41)"
# cylinder --> Circle(Point(0.2, 0.2), 0.05)
# x = 0.1 < x < 0.3     &&  y = 0.1 < y < 0.3
cylinder = "on_boundary && x[0]>0.1 && x[0]<0.3 && x[1]>0.1 && x[1]<0.3"

# MURALLA 1 - WALL 1
# cylinder1 = Circle(Point(0.7, 0.1), 0.035)
# x = 0.6 < x < 0.8     &&  y = 0.0 < y < 0.2
cylinder1 = "on_boundary && x[0]>0.6 && x[0]<0.8 && x[1]>0.0 && x[1]<0.2"
# cylinder2 = Circle(Point(0.7, 0.3), 0.035)
cylinder2 = "on_boundary && x[0]>0.6 && x[0]<0.8 && x[1]>0.2 && x[1]<0.4"
# cylinder3 = Circle(Point(0.7, 0.2), 0.035)
cylinder3 = "on_boundary && x[0]>0.6 && x[0]<0.8 && x[1]>0.1 && x[1]<0.3"

# MURALLA 2 - WALL 2
# cylinder4 = Circle(Point(1.3, 0.05), 0.02)
cylinder4 = "on_boundary && x[0]>1.2 && x[0]<1.4 && x[1]>0.0 && x[1]<0.1"
# cylinder5 = Circle(Point(1.4, 0.15), 0.02)
cylinder5 = "on_boundary && x[0]>1.3 && x[0]<1.5 && x[1]>0.1 && x[1]<0.2"
# cylinder6 = Circle(Point(1.5, 0.2), 0.02)
cylinder6 = "on_boundary && x[0]>1.4 && x[0]<1.6 && x[1]==2"
# cylinder7 = Circle(Point(1.4, 0.25), 0.02)
cylinder7 = "on_boundary && x[0]>1.3 && x[0]<1.5 && x[1]>0.2 && x[1]<0.3"
# cylinder8 = Circle(Point(1.3, 0.35), 0.02)
cylinder8 = "on_boundary && x[0]>1.2 && x[0]<1.4 && x[1]>0.3 && x[1]<0.4"

# Perfil de flujo
inflow_profile = ("4.0*1.5*x[1]*(0.41 - x[1]) / pow(0.41, 2)", "0")

# Definicion de condiciones de frontera
bcu_inflow = DirichletBC(V, Expression(inflow_profile, degree=2), inflow)
bcu_walls = DirichletBC(V, Constant((0, 0)), walls)
bcu_cylinder = DirichletBC(V, Constant((0, 0)), cylinder)
# wall 1
bcu_cylinder1 = DirichletBC(V, Constant((0,0)),cylinder1)
bcu_cylinder2 = DirichletBC(V, Constant((0,0)),cylinder2)
bcu_cylinder3 = DirichletBC(V, Constant((0,0)),cylinder3) 
#wall 2
bcu_cylinder4 = DirichletBC(V, Constant((0,0)),cylinder4)
bcu_cylinder5 = DirichletBC(V, Constant((0,0)),cylinder5)
bcu_cylinder6 = DirichletBC(V, Constant((0,0)),cylinder6)
bcu_cylinder7 = DirichletBC(V, Constant((0,0)),cylinder7)
bcu_cylinder8 = DirichletBC(V, Constant((0,0)),cylinder8)

bcp_outflow = DirichletBC(Q, Constant(0), outflow)

bcu = [bcu_inflow, bcu_walls, bcu_cylinder, bcu_cylinder1, bcu_cylinder2,bcu_cylinder3,
       bcu_cylinder4, bcu_cylinder5, bcu_cylinder6, bcu_cylinder7, bcu_cylinder8]
bcp = [bcp_outflow]

# Funciones para solucion en el tiempo (t)=_n || (t+1)=_
# Paso actual (t)
u_n = Function(V)
p_n = Function(Q)
# Paso siguiente (t+1)
u_ = Function(V)
p_ = Function(Q)

# Funciones variacionales ocupadas para Navier-Stokes
U = 0.5*(u_n + u)
n = FacetNormal(mesh)
f = Constant((0, 0))
k = Constant(dt)
mu = Constant(mu)

# Definicion de gradiente simetrico
def epsilon(u):
    return sym(nabla_grad(u))

# Definicion de tensor de estres (stress tensor)
def sigma(u, p):
    return 2*mu*epsilon(u) - p*Identity(len(u))

timeEndDefinition = time.time();

# **********************************
# MATRICES, FORMAS CUADRATICAS
# **********************************

timeStartMatrix = time.time();  

# Se ocupa IPCS por lo que se requieren las 3 expresiones necesarias.
# Velocidad predictiva: step 1
# Correccion de presion: step 2
# Correccion de velocidad: step 3

# *dx : Integral de volumen
# *ds : Integral de linea en frontera

# Definir problema variacional para paso 1
F1 = rho*dot((u - u_n) / k, v)*dx \
+ rho*dot(dot(u_n, nabla_grad(u_n)), v)*dx \
+ inner(sigma(U, p_n), epsilon(v))*dx \
+ dot(p_n*n, v)*ds - dot(2*mu*nabla_grad(U)*n, v)*ds \
- dot(f, v)*dx
a1 = lhs(F1)    # Left: Especifica incognitas(u_n) del lado izquierdo 
L1 = rhs(F1)    # Rigth: Especifica varibles(u_) conocidas del lado derecho

# Tanto en el paso 2 y 3, no se toma en cuenta coeficiente "rho" (densidad).
    # Ya que "rho = 1", se habla de agua y no hay cambio de densidad en el tiempo
    
# Definir problema variacional para paso 2
a2 = dot(nabla_grad(p), nabla_grad(q))*dx
L2 = dot(nabla_grad(p_n), nabla_grad(q))*dx - (rho/k)*div(u_)*q*dx

# Definir problema variacional para paso 3
a3 = dot(u, v)*dx
L3 = dot(u_, v)*dx - (k/rho)*dot(nabla_grad(p_ - p_n), v)*dx

# Ensamblar matrices
    # Cuando los coeficientes (rho, mu, etc) son constantes, 
    # cada una de las matrices es la misma en cada instante de tiempo.
A1 = assemble(a1)
A2 = assemble(a2)
A3 = assemble(a3)

# Aplicar condiciones de frontera a las matrices
[bc.apply(A1) for bc in bcu]
[bc.apply(A2) for bc in bcp]

timeEndMatrix =time.time();

# ******************************************
# Create progress bar
progress = Progress("Time-stepping",num_steps)
set_log_level(LogLevel.PROGRESS)

# ******************************************
# PASOS DE TIEMPO
# ******************************************

timeSteps_Start = time.time();

t = 0   # Tiempo cero (0). Puesta en marcha
for n in range(num_steps):
    
    t += dt     # Actualizar en primer salto de tiempo (dt)
    
    # Step 1: Velocidad predictiva
    b1 = assemble(L1)
    [bc.apply(b1) for bc in bcu]
    solve(A1, u_.vector(), b1, "bicgstab", "hypre_amg")
    
    # Step 2: Correccion de presión
    b2 = assemble(L2)
    [bc.apply(b2) for bc in bcp]
    solve(A2, p_.vector(), b2, "bicgstab", "hypre_amg")
    
    # Step 3: Correccion de velocidad
    b3 = assemble(L3)
    solve(A3, u_.vector(), b3, "cg", "sor")
    
    
    # Actualizar solucion anterior
    u_n.assign(u_)
    p_n.assign(p_)
    
    # Update progress bar
    progress += 1
    print("u max:", u_.vector().get_local())

timeSteps_Stop = time.time();

# timeDefinitionAndProcess - timeEndDefinition --> inicio y fin de ELEMENTO FINITO
# timeStartMatrix - timeEndMatrix --> inicio y fin de MATRICES, FORMAS CUADRATICAS
# timeSteps_Start - timeSteps_Stop --> inicion y fin de PASOS DE TIEMPO

time_mesh = timeCreationMesh_2 - timeCreationMesh_1
print(f"Tiempo Creacion Malla: {time_mesh} seg.")

time_def_fem = timeEndDefinition - timeDefinitionAndProcess 
print(f"Tiempo Definicion FEM: {time_def_fem} seg.")

time_matrix = timeEndMatrix - timeStartMatrix
print(f"Tiempo Creacion Matrix: {time_matrix} seg.")

time_steps = timeSteps_Stop - timeSteps_Start
print(f"Tiempo Pasos de Tiempo: {time_steps} seg.")

time_total = timeSteps_Stop - timeInit
print(f"Tiempo Total: {time_total} seg.")

time_parcial = timeSteps_Stop - timeCreationMesh_1
print(f"Tiempo Malla-FIN: {time_parcial} seg.")

# Hold plot
plot(u_,title="Velocidad Final")
plt.show()
plot(p_,title="Presion Final")
plt.show()