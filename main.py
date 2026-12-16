import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import cv2
from PIL import Image, ImageTk
from classifier import ObjectClassifier, box_corners


class CameraClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Camera Classifier")
        self.root.geometry("900x700")

        self.classifier = ObjectClassifier()
        self.camera = None
        self.update_job = None
        self.last_frame = None
        self.current_captures = []

        # Create notebook for tabs
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)

        # Create tabs
        self.create_learning_tab()
        self.create_recognition_tab()
        self.create_items_tab()

    def create_learning_tab(self):
        """Tab 1: Learn new objects"""
        self.learning_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.learning_frame, text="Learn New Items")

        # Camera display
        self.learning_label = tk.Label(self.learning_frame, bg="black")
        self.learning_label.pack(pady=10)

        # Info label
        self.learning_info = tk.Label(self.learning_frame, text="Captured: 0 images",
                                      font=("Arial", 12))
        self.learning_info.pack(pady=5)

        # Buttons frame
        btn_frame = tk.Frame(self.learning_frame)
        btn_frame.pack(pady=10)

        self.start_learning_btn = tk.Button(btn_frame, text="Start Camera",
                                            command=self.start_learning_camera,
                                            bg="#4CAF50", fg="white", font=("Arial", 12),
                                            padx=20, pady=10)
        self.start_learning_btn.pack(side=tk.LEFT, padx=5)

        self.capture_btn = tk.Button(btn_frame, text="Capture Image",
                                     command=self.capture_image,
                                     bg="#2196F3", fg="white", font=("Arial", 12),
                                     padx=20, pady=10, state=tk.DISABLED)
        self.capture_btn.pack(side=tk.LEFT, padx=5)

        self.save_btn = tk.Button(btn_frame, text="Save & Name Item",
                                  command=self.save_learned_item,
                                  bg="#FF9800", fg="white", font=("Arial", 12),
                                  padx=20, pady=10, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=5)

        self.stop_learning_btn = tk.Button(btn_frame, text="Stop Camera",
                                           command=self.stop_learning_camera,
                                           bg="#f44336", fg="white", font=("Arial", 12),
                                           padx=20, pady=10, state=tk.DISABLED)
        self.stop_learning_btn.pack(side=tk.LEFT, padx=5)

    def create_recognition_tab(self):
        """Tab 2: Recognize objects"""
        self.recognition_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.recognition_frame, text="Recognize Items")

        # Camera display
        self.recognition_label = tk.Label(self.recognition_frame, bg="black")
        self.recognition_label.pack(pady=10)

        # Result label
        self.result_label = tk.Label(self.recognition_frame, text="Show an item to identify",
                                     font=("Arial", 16, "bold"), fg="#2196F3")
        self.result_label.pack(pady=10)

        # Confidence label
        self.confidence_label = tk.Label(self.recognition_frame, text="",
                                         font=("Arial", 12))
        self.confidence_label.pack(pady=5)

        # Buttons
        btn_frame = tk.Frame(self.recognition_frame)
        btn_frame.pack(pady=10)

        self.start_recognition_btn = tk.Button(btn_frame, text="Start Recognition",
                                               command=self.start_recognition_camera,
                                               bg="#4CAF50", fg="white", font=("Arial", 12),
                                               padx=20, pady=10)
        self.start_recognition_btn.pack(side=tk.LEFT, padx=5)

        self.stop_recognition_btn = tk.Button(btn_frame, text="Stop Recognition",
                                              command=self.stop_recognition_camera,
                                              bg="#f44336", fg="white", font=("Arial", 12),
                                              padx=20, pady=10, state=tk.DISABLED)
        self.stop_recognition_btn.pack(side=tk.LEFT, padx=5)

    def create_items_tab(self):
        """Tab 3: View learned items"""
        self.items_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.items_frame, text="Learned Items")

        # Title
        title = tk.Label(self.items_frame, text="All Learned Items",
                         font=("Arial", 16, "bold"))
        title.pack(pady=10)

        # Listbox with scrollbar
        list_frame = tk.Frame(self.items_frame)
        list_frame.pack(fill='both', expand=True, padx=20, pady=10)

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.items_listbox = tk.Listbox(list_frame, font=("Arial", 12),
                                        yscrollcommand=scrollbar.set)
        self.items_listbox.pack(side=tk.LEFT, fill='both', expand=True)
        scrollbar.config(command=self.items_listbox.yview)

        # Buttons
        btn_frame = tk.Frame(self.items_frame)
        btn_frame.pack(pady=10)

        refresh_btn = tk.Button(btn_frame, text="Refresh List",
                                command=self.refresh_items_list,
                                bg="#2196F3", fg="white", font=("Arial", 12),
                                padx=20, pady=10)
        refresh_btn.pack(side=tk.LEFT, padx=5)

        delete_btn = tk.Button(btn_frame, text="Delete Selected",
                               command=self.delete_selected_item,
                               bg="#f44336", fg="white", font=("Arial", 12),
                               padx=20, pady=10)
        delete_btn.pack(side=tk.LEFT, padx=5)

        self.refresh_items_list()

    def open_camera(self):
        """Open the webcam. Returns False and explains the problem if it fails."""
        self.stop_learning_camera()
        self.stop_recognition_camera()
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.close_camera()
            messagebox.showerror(
                "Camera", "Could not open the camera. Check that it is connected "
                          "and that no other app is using it.")
            return False
        return True

    def close_camera(self):
        if self.update_job:
            self.root.after_cancel(self.update_job)
            self.update_job = None
        if self.camera:
            self.camera.release()
            self.camera = None
        self.last_frame = None

    def show_frame(self, label):
        """Read one picture and show it with the box drawn on it. Returns the picture."""
        ok, frame = self.camera.read()
        if not ok:
            return None
        self.last_frame = frame
        picture = frame.copy()
        left, top, right, bottom = box_corners(picture)
        cv2.rectangle(picture, (left, top), (right, bottom), (255, 255, 255), 2)
        height, width = picture.shape[:2]
        picture = cv2.resize(picture, (480 * width // height, 480))
        image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)))
        label.imgtk = image
        label.configure(image=image)
        return frame

    def start_learning_camera(self):
        if not self.open_camera():
            return
        self.current_captures = []
        self.learning_info.config(text="Captured: 0 images")
        self.start_learning_btn.config(state=tk.DISABLED)
        self.capture_btn.config(state=tk.NORMAL)
        self.stop_learning_btn.config(state=tk.NORMAL)
        self.update_learning_camera()

    def update_learning_camera(self):
        self.show_frame(self.learning_label)
        self.update_job = self.root.after(15, self.update_learning_camera)

    def capture_image(self):
        if self.last_frame is not None:
            self.current_captures.append(self.last_frame.copy())
            self.learning_info.config(
                text=f"Captured: {len(self.current_captures)} images")
            self.save_btn.config(state=tk.NORMAL)
            messagebox.showinfo("Success", "Image captured!")

    def save_learned_item(self):
        if not self.current_captures:
            messagebox.showwarning("Warning", "No images captured!")
            return

        item_name = simpledialog.askstring(
            "Item Name", "Enter the name for this item:")
        item_name = (item_name or "").strip()
        if item_name:
            self.classifier.learn_object(self.current_captures, item_name)
            messagebox.showinfo(
                "Success", f"Learned '{item_name}' with {len(self.current_captures)} images!")
            self.current_captures = []
            self.learning_info.config(text="Captured: 0 images")
            self.save_btn.config(state=tk.DISABLED)
            self.refresh_items_list()

    def stop_learning_camera(self):
        self.close_camera()
        self.learning_label.config(image='')
        self.start_learning_btn.config(state=tk.NORMAL)
        self.capture_btn.config(state=tk.DISABLED)
        self.stop_learning_btn.config(state=tk.DISABLED)

    def start_recognition_camera(self):
        if not self.open_camera():
            return
        self.start_recognition_btn.config(state=tk.DISABLED)
        self.stop_recognition_btn.config(state=tk.NORMAL)
        self.update_recognition_camera()

    def update_recognition_camera(self):
        frame = self.show_frame(self.recognition_label)
        if frame is not None:
            prediction, confidence = self.classifier.recognize_object(frame)
            if prediction:
                self.result_label.config(
                    text=f"Item: {prediction}", fg="#4CAF50")
                self.confidence_label.config(
                    text=f"Confidence: {confidence:.1f}%")
            else:
                self.result_label.config(text="Unknown item", fg="#f44336")
                self.confidence_label.config(text="")
        self.update_job = self.root.after(15, self.update_recognition_camera)

    def stop_recognition_camera(self):
        self.close_camera()
        self.recognition_label.config(image='')
        self.start_recognition_btn.config(state=tk.NORMAL)
        self.stop_recognition_btn.config(state=tk.DISABLED)
        self.result_label.config(text="Show an item to identify", fg="#2196F3")
        self.confidence_label.config(text="")

    def refresh_items_list(self):
        self.items_listbox.delete(0, tk.END)
        items = self.classifier.get_learned_items()
        if items:
            for item, count in items.items():
                self.items_listbox.insert(tk.END, f"{item} ({count} samples)")
        else:
            self.items_listbox.insert(tk.END, "No items learned yet")

    def delete_selected_item(self):
        selection = self.items_listbox.curselection()
        items = list(self.classifier.get_learned_items())
        if selection and items:
            item_name = items[selection[0]]
            if messagebox.askyesno("Confirm", f"Delete '{item_name}'?"):
                self.classifier.delete_item(item_name)
                self.refresh_items_list()
                messagebox.showinfo("Success", f"Deleted '{item_name}'")
        else:
            messagebox.showwarning("Warning", "No item selected!")

    def on_closing(self):
        self.close_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = CameraClassifierApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
