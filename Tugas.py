import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import os

def load_external_images(text_path, object_path):
    print("=" * 60)
    print("MEMUAT GAMBAR EXTERNAL")
    print("=" * 60)
    print(f"[*] Memuat gambar teks dari: {text_path}")
    print(f"[*] Memuat gambar objek dari: {object_path}")
    
    img_text = cv2.imread(text_path, cv2.IMREAD_GRAYSCALE)
    img_objects = cv2.imread(object_path, cv2.IMREAD_GRAYSCALE)
    
    if img_text is None:
        raise FileNotFoundError(f"File teks tidak ditemukan: {text_path}")
    if img_objects is None:
        raise FileNotFoundError(f"File objek tidak ditemukan: {object_path}")
    
    print("[✓] Gambar berhasil dimuat!")
    return img_text, img_objects

def run_ocr_pipeline(doc_img):
    """OCR Preprocessing Pipeline"""
    print("\n" + "=" * 60)
    print("OCR PREPROCESSING PIPELINE")
    print("=" * 60)
    start_time = time.time()
    
    # Binarization
    _, binary = cv2.threshold(doc_img, 128, 255, cv2.THRESH_BINARY_INV)
    
    # Opening 
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    
    # Closing 
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    
    # Final cleaning
    final_result = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open, iterations=1)
    
    end_time = time.time()
    
    # Visualisasi
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(doc_img, cmap='gray')
    axes[0].set_title('Original Document')
    axes[0].axis('off')
    
    axes[1].imshow(binary, cmap='gray')
    axes[1].set_title('Binary Threshold')
    axes[1].axis('off')
    
    axes[2].imshow(opened, cmap='gray')
    axes[2].set_title('Opening (Noise Removal)')
    axes[2].axis('off')
    
    axes[3].imshow(final_result, cmap='gray')
    axes[3].set_title('Final Result (Ready for OCR)')
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Evaluasi
    noise_before = np.sum(binary == 255) - np.sum(final_result == 255)
    
    print(f"\n[✓] Waktu Komputasi OCR: {end_time - start_time:.4f} detik")
    print(f"[✓] Noise pixels removed: {abs(noise_before)}")
    print(f"[✓] Hasil: Karakter lebih bersih dan tersambung")

def run_counting_pipeline(obj_img):
    """Object Counting dengan Watershed Algorithm"""
    print("\n" + "=" * 60)
    print("OBJECT COUNTING PIPELINE (WATERSHED)")
    print("=" * 60)
    start_time = time.time()
    
    # Thresholding
    _, binary = cv2.threshold(obj_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morphological Opening
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Distance Transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Sure Background
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    # Unknown Region
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # Connected Components
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    # Watershed
    img_color = cv2.cvtColor(obj_img, cv2.COLOR_GRAY2BGR)
    markers_result = cv2.watershed(img_color, markers)
    
    # Hitung objek
    unique_labels = np.unique(markers_result)
    count = len(unique_labels[unique_labels > 1])
    
    end_time = time.time()
    
    # Visualisasi
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(obj_img, cmap='gray')
    axes[0].set_title('Original Objects')
    axes[0].axis('off')
    
    axes[1].imshow(opening, cmap='gray')
    axes[1].set_title('Opening')
    axes[1].axis('off')
    
    axes[2].imshow(dist_transform, cmap='gray')
    axes[2].set_title('Distance Transform')
    axes[2].axis('off')
    
    axes[3].imshow(sure_fg, cmap='gray')
    axes[3].set_title('Sure Foreground')
    axes[3].axis('off')
    
    result_color = np.zeros_like(obj_img)
    result_color[markers_result > 1] = 255
    axes[4].imshow(result_color, cmap='gray')
    axes[4].set_title(f'Watershed Result\nCount: {count}')
    axes[4].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n[✓] Waktu Komputasi Counting: {end_time - start_time:.4f} detik")
    print(f"[✓] Jumlah Objek Terdeteksi: {count}")

def run_experiments(obj_img):
    print("\n" + "=" * 60)
    print("EKSPERIMEN KERNEL & SHAPE")
    print("=" * 60)
    
    shapes = [cv2.MORPH_RECT, cv2.MORPH_CROSS, cv2.MORPH_ELLIPSE]
    shape_names = ['Rectangle', 'Cross', 'Ellipse']
    sizes = [3, 5, 7]
    
    fig, axes = plt.subplots(len(sizes), len(shapes), figsize=(15, 9))
    
    for i, size in enumerate(sizes):
        for j, shape in enumerate(shapes):
            kernel = cv2.getStructuringElement(shape, (size, size))
            res = cv2.dilate(obj_img, kernel, iterations=1)
            axes[i, j].imshow(res, cmap='gray')
            axes[i, j].set_title(f'Size: {size}x{size}\nShape: {shape_names[j]}')
            axes[i, j].axis('off')
    
    plt.suptitle("Efek Dilation dengan Variasi Kernel", fontsize=16, y=0.995)
    plt.tight_layout()
    plt.show()
    
    print("[✓] Eksperimen kernel selesai")

def run_advanced_operations(obj_img):
    """Operasi Morfologi Majemuk"""
    print("\n" + "=" * 60)
    print("OPERASI MAJEMUK (GRADIENT, TOP-HAT, BLACK-HAT)")
    print("=" * 60)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    
    # Gradient Morphology
    gradient = cv2.morphologyEx(obj_img, cv2.MORPH_GRADIENT, kernel)
    
    # Top Hat
    tophat = cv2.morphologyEx(obj_img, cv2.MORPH_TOPHAT, kernel)
    
    # Black Hat
    blackhat = cv2.morphologyEx(obj_img, cv2.MORPH_BLACKHAT, kernel)
    
    # Visualisasi
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(obj_img, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(gradient, cmap='gray')
    axes[1].set_title('Morphological Gradient\n(Boundary Detection)')
    axes[1].axis('off')
    
    axes[2].imshow(tophat, cmap='gray')
    axes[2].set_title('Top Hat\n(Bright Details)')
    axes[2].axis('off')
    
    axes[3].imshow(blackhat, cmap='gray')
    axes[3].set_title('Black Hat\n(Dark Details)')
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("[✓] Operasi majemuk selesai")

def run_erosion_dilation_analysis(img_noisy):
    """Analisis Erosi dan Dilasi dengan variasi iterasi"""
    print("\n" + "=" * 60)
    print("ANALISIS EROSI DAN DILASI (VARIASI ITERASI)")
    print("=" * 60)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    iterations = [1, 2, 3]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 5))
    
    # Erosion
    for i, it in enumerate(iterations):
        result = cv2.erode(img_noisy, kernel, iterations=it)
        axes[0, i].imshow(result, cmap='gray')
        axes[0, i].set_title(f'Erosion\nIterations: {it}')
        axes[0, i].axis('off')
    
    # Dilation
    for i, it in enumerate(iterations):
        result = cv2.dilate(img_noisy, kernel, iterations=it)
        axes[1, i].imshow(result, cmap='gray')
        axes[1, i].set_title(f'Dilation\nIterations: {it}')
        axes[1, i].axis('off')
    
    plt.suptitle("Efek Variasi Iterasi pada Erosi dan Dilasi", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
    
    print("[✓] Analisis erosion-dilation selesai")

def main():
    """Main Function"""
    print("\n" + "=" * 60)
    print("TUGAS MORFOLOGI CITRA DIGITAL")
    print("Pipeline untuk OCR Preprocessing dan Object Counting")
    print("=" * 60)
   
    path_teks = r"D:\Kuliah\Semester 4\Pengolahan Citra Digital\Pertemuan 10\Citra A.png"
    path_objek = r"D:\Kuliah\Semester 4\Pengolahan Citra Digital\Pertemuan 10\Citra B.png"
    
    try:
        # Load images
        img_text, img_objects = load_external_images(path_teks, path_objek)
        
        # 1. OCR Pipeline
        run_ocr_pipeline(img_text)
        
        # 2. Object Counting
        run_counting_pipeline(img_objects)
        
        # 3. Erosion-Dilation Analysis
        _, binary_text = cv2.threshold(img_text, 128, 255, cv2.THRESH_BINARY_INV)
        run_erosion_dilation_analysis(binary_text)
        
        # 4. Kernel Experiments
        run_experiments(img_objects)
        
        # 5. Advanced Operations
        run_advanced_operations(img_objects)
        
        print("\n" + "=" * 60)
        print("✓ SEMUA PIPELINE SELESAI!")
        print("=" * 60)
        print("\nKesimpulan:")
        print("1. Opening efektif untuk noise removal")
        print("2. Closing efektif untuk menyambung objek terputus")
        print("3. Watershed + Distance Transform dapat memisahkan objek overlapping")
        print("4. Ukuran dan bentuk kernel mempengaruhi hasil operasi morfologi")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nSolusi:")
        print("1. Pastikan file gambar sudah didownload")
        print("2. Periksa path file di bagian main()")
        print("3. Gunakan raw string (r'...') untuk path Windows")
        
    except Exception as e:
        print(f"\n❌ ERROR TAK TERDUGA: {e}")
        print("Jangan panik sayang, coba lagi ya...")

if __name__ == "__main__":
    main()