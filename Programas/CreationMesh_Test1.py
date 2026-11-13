#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov  3 21:36:41 2026

@author: lafb
"""

from fenics import *
from mshr import *
from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
import time

NED= 90            # Numero de divisiones en malla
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
mesh = generate_mesh(domain, NED)

timeCreationMesh_2 = time.time();
tiempo_transcurrido = timeCreationMesh_2 - timeCreationMesh_1
print(f"Tiempo de ejecución: {tiempo_transcurrido} segundos")

# Grafica de malla
plt.figure()
plot(mesh,title="MALLA")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()