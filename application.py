import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
import os
import shutil
from slicer import slice_image
import threading


CLASSES_6 = ["Anthropogenic", 'Bushes', 'Landing', 'Non-Vegetation Field', 'Summer Forrest', 'Water River']

current_model = None
model_input_shape = (64, 64)


def load_model_file():
    global current_model
    file_path = filedialog.askopenfilename(filetypes=[("Keras Model", "*.keras"), ("H5 Model", "*.h5")])
    if not file_path:
        return
    
    try:
        status_label.config(text="Завантаження моделі...", fg="blue")
        window.update()
        current_model = tf.keras.models.load_model(file_path)
        status_label.config(text=f"Модель завантажено: {os.path.basename(file_path)}", fg="green")
        
        output_shape = current_model.output_shape[-1]
        info_label.config(text=f"Модель розрахована на {output_shape} класів.")
        
    except Exception as e:
        status_label.config(text="Помилка завантаження!", fg="red")
        messagebox.showerror("Помилка", f"Не вдалося завантажити модель:\n{str(e)}")

def preprocess_image(img_path):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=model_input_shape)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    return img_batch, img

def predict_single_image():
    if current_model is None:
        messagebox.showwarning("Увага", "Спочатку завантажте модель!")
        return

    file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
    if not file_path:
        return

    try:
        img_batch, original_img = preprocess_image(file_path)
        predictions = current_model.predict(img_batch, verbose=0)[0]
        
        display_img = original_img.resize((250, 250)) 
        tk_img = ImageTk.PhotoImage(display_img)
        image_label.config(image=tk_img)
        image_label.image = tk_img

        result_text.delete(1.0, tk.END)
        
        max_idx = np.argmax(predictions)
        
        current_classes = CLASSES_6[:len(predictions)]
        
        for i, prob in enumerate(predictions):
            class_name = current_classes[i] if i < len(current_classes) else f"Class {i}"
            text_line = f"{class_name}: {prob:.4f}\n"
            
            result_text.insert(tk.END, text_line)
            
            if i == max_idx:
                result_text.tag_add("max_prob", f"{i+1}.0", f"{i+1}.end")
                result_text.tag_config("max_prob", foreground="red", font=("Arial", 12, "bold"))

    except Exception as e:
        messagebox.showerror("Помилка", f"Помилка класифікації:\n{str(e)}")

def run_slicing_and_sorting(image_path, output_root):
    try:
        window.update()
        num_classes_model = current_model.output_shape[-1]
        active_classes = CLASSES_6[:num_classes_model]
        
        for cls in active_classes:
            os.makedirs(os.path.join(output_root, cls), exist_ok=True)

        img = Image.open(image_path)
        img_w, img_h = img.size
        step = 64
        
        count = 0
        
        for y in range(0, img_h, step):
            for x in range(0, img_w, step):
                box = (x, y, x + step, y + step)
                tile = img.crop(box)           
                if tile.size != (64, 64):
                    continue
                tile_arr = tf.keras.preprocessing.image.img_to_array(tile)
                tile_batch = np.expand_dims(tile_arr, axis=0)

                preds = current_model.predict(tile_batch, verbose=0)[0]
                max_idx = np.argmax(preds)
                predicted_class = active_classes[max_idx]

                save_name = f"tile_{y}_{x}.png"
                save_path = os.path.join(output_root, predicted_class, save_name)
                tile.save(save_path)
                count += 1
                
                if count % 10 == 0:
                     batch_status_label.config(text=f"Оброблено: {count} фрагментів")

        batch_status_label.config(text=f"Всі {count} зображень оброблено.", fg="green")

    except Exception as e:
        batch_status_label.config(text="Помилка при обробці.", fg="red")
        print(e)

def process_large_map_thread():
    if current_model is None:
        messagebox.showwarning("Увага", "Спочатку завантажте модель!")
        return

    file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif")])
    if not file_path:
        return

    output_dir = filedialog.askdirectory(title="Оберіть папку для збереження результатів")
    if not output_dir:
        return

    threading.Thread(target=run_slicing_and_sorting, args=(file_path, output_dir)).start()


window = tk.Tk()
window.title("Lab 4")
window.geometry('950x650')

main_frame = tk.Frame(window, padx=10, pady=10)
main_frame.pack(fill=tk.BOTH, expand=True)

top_frame = tk.Frame(main_frame, relief=tk.RAISED, borderwidth=1)
top_frame.pack(fill=tk.X, pady=(0, 10))

btn_load = tk.Button(top_frame, text="Завантажити модель", command=load_model_file, bg="#ddd", height=2)
btn_load.pack(side=tk.LEFT, padx=10, pady=10)

status_label = tk.Label(top_frame, text="Модель не завантажено", font=("Arial", 10))
status_label.pack(side=tk.LEFT, padx=10)

info_label = tk.Label(top_frame, text="", font=("Arial", 9, "italic"))
info_label.pack(side=tk.LEFT, padx=10)

content_frame = tk.Frame(main_frame)
content_frame.pack(fill=tk.BOTH, expand=True)

left_frame = tk.LabelFrame(content_frame, text="Класифікація одного зображення", width=450)
left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

btn_single = tk.Button(left_frame, text="Обрати зображення", command=predict_single_image, bg="lightblue")
btn_single.pack(pady=10)

image_label = tk.Label(left_frame, bg="#f0f0f0", relief=tk.SUNKEN)
image_label.pack(pady=10, fill=tk.BOTH, expand=True)

result_lbl_title = tk.Label(left_frame, text="Ймовірності по класах:", font=("Arial", 10, "bold"))
result_lbl_title.pack(anchor="w", padx=10)

result_text = tk.Text(left_frame, height=8, width=40, font=("Courier", 10))
result_text.pack(padx=10, pady=10)

right_frame = tk.LabelFrame(content_frame, text="Обробка великого зображення", width=450)
right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

lbl_instr = tk.Label(right_frame, justify=tk.LEFT)
lbl_instr.pack(pady=10)

btn_batch = tk.Button(right_frame, text="Завантажити зображення", command=process_large_map_thread, bg="lightgreen", height=2)
btn_batch.pack(pady=20)

batch_status_label = tk.Label(right_frame, text="Очікування...", font=("Arial", 10))
batch_status_label.pack(pady=10)

window.mainloop()