# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 12:20:17 2025

@author: Lucia
"""
import numpy as np
from scipy.fftpack import fftn, ifftn, fftshift, ifftshift
import matplotlib.pyplot as plt

def create_centered_kernel(image_shape, radius=10):
    """Crea un kernel PSF perfectamente centrado"""
    kernel = np.zeros(image_shape)
    center = np.array(image_shape) // 2
    
    y, x = np.ogrid[-center[0]:image_shape[0]-center[0], 
                    -center[1]:image_shape[1]-center[1]]
    
    distance = np.sqrt(x**2 + y**2)
    kernel = np.sqrt(np.maximum(radius**2 - distance**2, 0))
    kernel = kernel / np.sum(kernel)  # Normalización
    
    return ifftshift(kernel)  # Centrado para FFT

def lucy_deconvolution(image, psf):
    """Algoritmo Lucy-Richardson optimizado"""
    # Preprocesamiento
    image = image.astype(np.float64)
    psf = psf.astype(np.float64)
    
    # Normalización de la imagen
    img_min, img_max = np.min(image), np.max(image)
    image_norm = (image - img_min) / (img_max - img_min)
    
    # Preparación PSF
    H = fftn(psf)
    H_conj = np.conj(H)
    
    # Inicialización
    J = image_norm.copy()
    last_J = np.zeros_like(J)
    
    for i in range(iterations):
        # Paso de convolución
        reblur = np.real(ifftn(H * fftn(J)))
        
        # Cálculo de ratio con protección numérica
        ratio = image_norm / (reblur + 1e-12)
        
        # Aplicar damping
        if damping > 0:
            ratio = np.minimum(ratio, 1 + damping)
            
            # plt.title('Ratuio')
            # plt.imshow(ratio, cmap='hot')
            # plt.colorbar()
            # plt.tight_layout()
            # plt.show()
        
        # Actualización
        last_J = J.copy()
        J = J * np.real(ifftn(H_conj * fftn(ratio)))
        
        # Restricción de positividad
        J = np.maximum(J, 0)
        
        # Monitorización
        if i % 10 == 0:
            delta = np.sum(np.abs(J - last_J)) / np.sum(J)
            print(f"Iter {i+1}/{iterations} - Cambio relativo: {delta:.2e}")
    
    # Reescalado a rango original
    return J * (img_max - img_min) + img_min

# ----------------------------------------------------------
# Ejecución completa con comparación a referencia
# ----------------------------------------------------------

# Parámetros
psf_radius = 50  # Radio en píxeles
k = 3  # Índice de imagen a procesar
iterations = 1
damping = 0.03

# 1. Cargar datos
all_images = np.load(f'PSFs_weighted_R{psf_radius}nm_L100nm512x512.npy')
convolve_image = all_images[k]
reference_image = np.load('PSFs_pount_L100nm512x512.npy')
original_image = reference_image[k]

# 2. Crear kernel
psf_kernel = create_centered_kernel(convolve_image.shape, radius=psf_radius)

# 3. Verificación visual del kernel
plt.figure(figsize=(15, 5))
plt.subplot(131)
plt.title('Perfil del Kernel (Horizontal)')
plt.plot(psf_kernel[len(psf_kernel)//2, :], 'b-')
plt.axvline(x=len(psf_kernel)//2, color='r', linestyle='--', label='Centro')
plt.xlabel('Posición (píxeles)')
plt.ylabel('Intensidad')
plt.legend()
plt.grid(True)

plt.subplot(132)
plt.title('Perfil del Kernel (Vertical)')
plt.plot(psf_kernel[:, len(psf_kernel)//2], 'g-')
plt.axvline(x=len(psf_kernel)//2, color='r', linestyle='--', label='Centro')
plt.xlabel('Posición (píxeles)')
plt.ylabel('Intensidad')
plt.legend()
plt.grid(True)

plt.subplot(133)
plt.title('Kernel (Vista 2D)')
plt.imshow(fftshift(psf_kernel), cmap='hot')
plt.colorbar()
plt.tight_layout()
plt.show()

# 4. Deconvolución
deconvolved_image = lucy_deconvolution(
    image=convolve_image,
    psf=psf_kernel)

# 5. Visualización de resultados comparativos
plt.figure(figsize=(18, 6))

# Imagen convolucionada original
plt.subplot(141)
plt.title('Imagen Convolucionada')
plt.imshow(convolve_image, cmap='gray', 
           vmin=np.percentile(convolve_image, 1),
           vmax=np.percentile(convolve_image, 99))
plt.colorbar()

# Imagen de referencia
plt.subplot(142)
plt.title('Imagen de Referencia (Punto)')
plt.imshow(original_image, cmap='gray',
           vmin=np.percentile(original_image, 1),
           vmax=np.percentile(original_image, 99))
plt.colorbar()

# Resultado de deconvolución
plt.subplot(143)
plt.title('Resultado Deconvolución')
plt.imshow(deconvolved_image, cmap='gray',
           vmin=np.percentile(deconvolved_image, 1),
           vmax=np.percentile(deconvolved_image, 99))
plt.colorbar()

# Diferencia con referencia
plt.subplot(144)
difference = deconvolved_image - original_image
plt.title('Diferencia (Deconv - Referencia)')
plt.imshow(difference, cmap='coolwarm',
           vmin=np.percentile(difference, 1),
           vmax=np.percentile(difference, 99))
plt.colorbar()
plt.tight_layout()
plt.show()

# 6. Comparación cuantitativa
plt.figure(figsize=(12, 6))

# Perfiles centrales
center_line = convolve_image.shape[0] // 2
x = np.arange(convolve_image.shape[1])

plt.plot(x, convolve_image[center_line, :], 'b-', label='Convolucionada', alpha=0.7)
plt.plot(x, original_image[center_line, :], 'k--', label='Referencia', linewidth=2)
plt.plot(x, deconvolved_image[center_line, :], 'r-', label='Deconvolucionada', alpha=0.8)

plt.title('Comparación de Perfiles Centrales')
plt.xlabel('Posición (píxeles)')
plt.ylabel('Intensidad')
plt.legend()
plt.grid(True)
plt.show()

# # Métricas de calidad
# mse = np.mean((deconvolved_image - original_image)**2)
# psnr = 10 * np.log10(np.max(original_image)**2 / mse)
# ssim = compare_ssim(original_image, deconvolved_image, data_range=deconvolved_image.max() - deconvolved_image.min())

# print(f"\nMétricas de Calidad:")
# print(f"- MSE: {mse:.4f}")
# print(f"- PSNR: {psnr:.2f} dB")
# print(f"- SSIM: {ssim:.4f}")


# # Parámetros para guardar múltiples planos
# selected_indices = [0, 1, 2, 3]
# deconv_stack = []

# for k in selected_indices:
#     print(f"Procesando k={k}")
#     convolve_image = all_images[k]
#     psf_kernel = create_centered_kernel(convolve_image.shape, radius=psf_radius)
#     deconv = lucy_deconvolution(convolve_image, psf_kernel)
#     deconv_stack.append(deconv)

# # Convertir lista a array 3D (n_planes, height, width)
# deconv_array = np.stack(deconv_stack, axis=0)

# # Guardar en archivo .npy
# np.save(f'deconvoluciones_k{selected_indices[0]}-{selected_indices[-1]}.npy', deconv_array)
# print("Deconvoluciones guardadas en archivo .npy.")
