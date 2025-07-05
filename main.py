"""
Main application entry point with plugin system
"""
import tkinter as tk
from controllers.main_controller import MainController

def main():
    """Main function to run the application"""
    root = tk.Tk()
    controller = MainController(root)
    root.mainloop()

if __name__ == "__main__":
    main()