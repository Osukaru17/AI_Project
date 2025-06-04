#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para instalar dependencias faltantes automáticamente
"""

import subprocess
import sys
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def install_package(package_name):
    """Instala un paquete usando pip"""
    try:
        logger.info(f"[INSTALL] Instalando {package_name}...")
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", package_name
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info(f"[OK] {package_name} instalado exitosamente")
            return True
        else:
            logger.error(f"[ERROR] Error instalando {package_name}: {result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"[ERROR] Excepción instalando {package_name}: {e}")
        return False

def check_package(package_name):
    """Verifica si un paquete está instalado"""
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

def main():
    """Función principal"""
    print("=" * 60)
    print("INSTALADOR DE DEPENDENCIAS - BOT TRADING BITCOIN v2.0")
    print("=" * 60)
    
    # Lista de paquetes requeridos
    required_packages = [
        'numpy',
        'pandas', 
        'tensorflow',
        'scikit-learn',
        'requests',
        'pyyaml',
        'joblib'
    ]
    
    # Paquetes opcionales (para mejorar funcionalidad)
    optional_packages = [
        'optuna',
        'matplotlib',
        'seaborn',
        'plotly',
        'tqdm'
    ]
    
    print(f"\n[INFO] Verificando {len(required_packages)} paquetes requeridos...")
    
    missing_required = []
    missing_optional = []
    
    # Verificar paquetes requeridos
    for package in required_packages:
        if check_package(package):
            print(f"[OK] {package} - Ya instalado")
        else:
            missing_required.append(package)
            print(f"[MISSING] {package} - Faltante")
    
    # Verificar paquetes opcionales
    print(f"\n[INFO] Verificando {len(optional_packages)} paquetes opcionales...")
    for package in optional_packages:
        if check_package(package):
            print(f"[OK] {package} - Ya instalado")
        else:
            missing_optional.append(package)
            print(f"[OPTIONAL] {package} - Faltante (mejorará funcionalidad)")
    
    # Instalar paquetes faltantes
    if missing_required:
        print(f"\n[INSTALL] Instalando {len(missing_required)} paquetes requeridos...")
        installed_count = 0
        
        for package in missing_required:
            if install_package(package):
                installed_count += 1
        
        print(f"\n[SUMMARY] Instalados {installed_count}/{len(missing_required)} paquetes requeridos")
        
        if installed_count == len(missing_required):
            print("[SUCCESS] Todas las dependencias requeridas instaladas!")
        else:
            print("[WARNING] Algunas instalaciones fallaron")
    else:
        print("\n[SUCCESS] Todas las dependencias requeridas ya están instaladas!")
    
    # Preguntar por paquetes opcionales
    if missing_optional:
        print(f"\n[OPTIONAL] ¿Instalar {len(missing_optional)} paquetes opcionales? (y/n): ", end="")
        try:
            response = input().strip().lower()
            if response in ['y', 'yes', 's', 'si']:
                print("[INSTALL] Instalando paquetes opcionales...")
                optional_installed = 0
                
                for package in missing_optional:
                    if install_package(package):
                        optional_installed += 1
                
                print(f"[SUMMARY] Instalados {optional_installed}/{len(missing_optional)} paquetes opcionales")
            else:
                print("[SKIP] Paquetes opcionales omitidos")
        except KeyboardInterrupt:
            print("\n[SKIP] Instalación cancelada por el usuario")
    
    print("\n" + "=" * 60)
    print("INSTALACIÓN COMPLETADA")
    print("=" * 60)
    print("[NEXT] Ahora puedes ejecutar:")
    print("python all_in_one.py full")

if __name__ == "__main__":
    main()