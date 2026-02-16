"""Tkinter GUI for the RAG application with Apple-inspired design."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from typing import Optional, Callable, List
import threading

from config import UI_COLORS, UI_FONTS, TOP_K_RESULTS
from storage.vector_store import SearchResult
from models.tix_assistant import TixAssistant


class RAGApp:
    """
    Main application GUI with Apple-inspired cream/white design.

    Features:
    - Database folder selector
    - Search input field
    - Results list with file names
    - Open in Temp button
    - Index/Re-index button
    - Status bar
    """

    def __init__(self, root: tk.Tk):
        """
        Initialize the RAG application.

        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("RAG Document Search")
        self.root.geometry("1100x650")
        self.root.minsize(900, 500)

        # Configure colors
        self.colors = UI_COLORS
        self.fonts = UI_FONTS

        # State
        self.database_path: Optional[Path] = None
        self.search_results: List[SearchResult] = []

        # Callbacks (to be set by main.py)
        self.on_index: Optional[Callable[[Path], int]] = None
        self.on_search: Optional[Callable[[str], List[SearchResult]]] = None
        self.on_open_results: Optional[Callable[[List[Path]], None]] = None
        self.on_count_files: Optional[Callable[[Path], int]] = None

        # TIX Assistant
        self.tix = TixAssistant()
        self.tix_loading = False

        # Setup UI
        self._configure_styles()
        self._create_widgets()

        # Load TIX in background and show greeting
        self._init_tix()

    def _configure_styles(self) -> None:
        """Configure ttk styles for Apple-inspired look."""
        self.root.configure(bg=self.colors['background'])

        style = ttk.Style()
        style.theme_use('clam')

        # Configure general styles
        style.configure(
            'TFrame',
            background=self.colors['background']
        )

        style.configure(
            'Card.TFrame',
            background=self.colors['card']
        )

        style.configure(
            'TLabel',
            background=self.colors['background'],
            foreground=self.colors['text'],
            font=self.fonts['body']
        )

        style.configure(
            'Heading.TLabel',
            font=self.fonts['heading'],
            foreground=self.colors['text']
        )

        style.configure(
            'Secondary.TLabel',
            foreground=self.colors['text_secondary'],
            font=self.fonts['small']
        )

        # Button styles
        style.configure(
            'Accent.TButton',
            background=self.colors['accent'],
            foreground='white',
            font=self.fonts['body'],
            padding=(20, 10)
        )

        style.map(
            'Accent.TButton',
            background=[('active', self.colors['accent_hover'])]
        )

        style.configure(
            'TButton',
            font=self.fonts['body'],
            padding=(15, 8)
        )

        # Entry style
        style.configure(
            'TEntry',
            font=self.fonts['body'],
            padding=10
        )

    def _create_widgets(self) -> None:
        """Create all UI widgets."""
        # Container for main content and TIX panel
        container = ttk.Frame(self.root, style='TFrame')
        container.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)

        # Left side - Main content
        main_frame = ttk.Frame(container, style='TFrame')
        main_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 10))

        # Title
        title_label = ttk.Label(
            main_frame,
            text="RAG Document Search",
            style='Heading.TLabel'
        )
        title_label.pack(anchor='w', pady=(0, 20))

        # Database folder section
        self._create_folder_section(main_frame)

        # Search section
        self._create_search_section(main_frame)

        # Results section
        self._create_results_section(main_frame)

        # Action buttons
        self._create_action_buttons(main_frame)

        # Right side - TIX Chat Panel
        self._create_tix_panel(container)

        # Status bar
        self._create_status_bar()

    def _create_folder_section(self, parent: ttk.Frame) -> None:
        """Create the database folder selection section."""
        folder_frame = ttk.Frame(parent, style='TFrame')
        folder_frame.pack(fill=tk.X, pady=(0, 15))

        ttk.Label(
            folder_frame,
            text="Database Folder:",
            style='TLabel'
        ).pack(side=tk.LEFT)

        self.folder_var = tk.StringVar(value="No folder selected")
        self.folder_label = ttk.Label(
            folder_frame,
            textvariable=self.folder_var,
            style='Secondary.TLabel'
        )
        self.folder_label.pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)

        browse_btn = ttk.Button(
            folder_frame,
            text="Browse...",
            command=self._browse_folder
        )
        browse_btn.pack(side=tk.RIGHT)

        self.index_btn = ttk.Button(
            folder_frame,
            text="Index",
            command=self._index_folder,
            state=tk.DISABLED
        )
        self.index_btn.pack(side=tk.RIGHT, padx=(0, 10))

    def _create_search_section(self, parent: ttk.Frame) -> None:
        """Create the search input section."""
        search_frame = ttk.Frame(parent, style='TFrame')
        search_frame.pack(fill=tk.X, pady=(0, 15))

        # Search entry with placeholder behavior
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(
            search_frame,
            textvariable=self.search_var,
            font=self.fonts['body']
        )
        self.search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8)

        # Bind Enter key to search
        self.search_entry.bind('<Return>', lambda e: self._perform_search())

        self.search_btn = ttk.Button(
            search_frame,
            text="Search",
            command=self._perform_search,
            style='Accent.TButton'
        )
        self.search_btn.pack(side=tk.RIGHT, padx=(10, 0))

    def _create_results_section(self, parent: ttk.Frame) -> None:
        """Create the results list section."""
        results_frame = ttk.Frame(parent, style='TFrame')
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 15))

        ttk.Label(
            results_frame,
            text="Results:",
            style='TLabel'
        ).pack(anchor='w', pady=(0, 5))

        # Results listbox with scrollbar
        list_frame = ttk.Frame(results_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.results_listbox = tk.Listbox(
            list_frame,
            font=self.fonts['body'],
            bg=self.colors['card'],
            fg=self.colors['text'],
            selectbackground=self.colors['accent'],
            selectforeground='white',
            borderwidth=1,
            relief='solid',
            highlightthickness=0,
            yscrollcommand=scrollbar.set
        )
        self.results_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.results_listbox.yview)

        # Bind double-click to show preview
        self.results_listbox.bind('<Double-Button-1>', self._show_preview)

    def _create_action_buttons(self, parent: ttk.Frame) -> None:
        """Create action buttons section."""
        button_frame = ttk.Frame(parent, style='TFrame')
        button_frame.pack(fill=tk.X, pady=(0, 10))

        self.open_temp_btn = ttk.Button(
            button_frame,
            text="Open Results in Temp Folder",
            command=self._open_in_temp,
            state=tk.DISABLED
        )
        self.open_temp_btn.pack(side=tk.LEFT)

        self.clear_btn = ttk.Button(
            button_frame,
            text="Clear Results",
            command=self._clear_results
        )
        self.clear_btn.pack(side=tk.RIGHT)

    def _create_status_bar(self) -> None:
        """Create status bar at bottom of window."""
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            style='Secondary.TLabel',
            anchor='w'
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=30, pady=10)

    def _browse_folder(self) -> None:
        """Open folder browser dialog."""
        folder = filedialog.askdirectory(
            title="Select Database Folder"
        )
        if folder:
            self.database_path = Path(folder)
            self.folder_var.set(str(self.database_path))
            self.index_btn.config(state=tk.NORMAL)
            self.set_status(f"Selected: {self.database_path.name}")

    def _index_folder(self) -> None:
        """Index the selected folder."""
        if not self.database_path or not self.on_index:
            return

        # Check file count first
        if self.on_count_files:
            file_count = self.on_count_files(self.database_path)
            if file_count > 5000:
                messagebox.showwarning(
                    "Too Many Files",
                    f"This folder contains {file_count:,} files.\n\n"
                    f"Maximum supported is 5,000 files.\n"
                    f"Please select a smaller folder with specific documents."
                )
                return
            elif file_count > 1000:
                proceed = messagebox.askyesno(
                    "Large Folder",
                    f"This folder contains {file_count:,} files.\n\n"
                    f"Indexing may take a while and use significant memory.\n"
                    f"For best results, use folders with fewer than 1,000 files.\n\n"
                    f"Continue anyway?"
                )
                if not proceed:
                    return
            elif file_count == 0:
                messagebox.showinfo(
                    "No Files Found",
                    "No supported files found in this folder.\n\n"
                    "Supported types: .txt, .md, .py, .js, .json, .csv, .pdf"
                )
                return

        self.set_status("Indexing files...")
        self.index_btn.config(state=tk.DISABLED)

        def do_index():
            try:
                count = self.on_index(self.database_path)
                self.root.after(0, lambda: self.set_status(f"Indexed {count:,} documents!"))
            except Exception as e:
                self.root.after(0, lambda: self.set_status(f"Error: {e}"))
            finally:
                self.root.after(0, lambda: self.index_btn.config(state=tk.NORMAL))

        thread = threading.Thread(target=do_index, daemon=True)
        thread.start()

    def _perform_search(self) -> None:
        """Perform search with current query."""
        query = self.search_var.get().strip()
        if not query or not self.on_search:
            return

        self.set_status("Searching...")
        self.search_btn.config(state=tk.DISABLED)

        def do_search():
            try:
                results = self.on_search(query)
                self.root.after(0, lambda: self._display_results(results))
            except Exception as e:
                self.root.after(0, lambda: self.set_status(f"Error: {e}"))
            finally:
                self.root.after(0, lambda: self.search_btn.config(state=tk.NORMAL))

        thread = threading.Thread(target=do_search, daemon=True)
        thread.start()

    def _display_results(self, results: List[SearchResult]) -> None:
        """Display search results in the listbox."""
        self.search_results = results
        self.results_listbox.delete(0, tk.END)

        if not results:
            self.set_status("No results found")
            self.open_temp_btn.config(state=tk.DISABLED)
            return

        for result in results:
            score_pct = result.score * 100
            self.results_listbox.insert(
                tk.END,
                f"{result.file_name} ({score_pct:.1f}% match)"
            )

        self.set_status(f"Found {len(results)} matching files")
        self.open_temp_btn.config(state=tk.NORMAL)

    def _show_preview(self, event) -> None:
        """Show preview of selected result."""
        selection = self.results_listbox.curselection()
        if not selection or not self.search_results:
            return

        idx = selection[0]
        result = self.search_results[idx]

        preview_window = tk.Toplevel(self.root)
        preview_window.title(f"Preview: {result.file_name}")
        preview_window.geometry("600x400")
        preview_window.configure(bg=self.colors['background'])

        # Preview text
        text_frame = ttk.Frame(preview_window)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        preview_text = tk.Text(
            text_frame,
            font=self.fonts['body'],
            bg=self.colors['card'],
            fg=self.colors['text'],
            wrap=tk.WORD,
            yscrollcommand=scrollbar.set
        )
        preview_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=preview_text.yview)

        preview_text.insert(tk.END, result.content_preview)
        preview_text.config(state=tk.DISABLED)

    def _open_in_temp(self) -> None:
        """Copy results to temp folder and open."""
        if not self.search_results or not self.on_open_results:
            return

        file_paths = [r.file_path for r in self.search_results]
        try:
            self.on_open_results(file_paths)
            self.set_status(f"Copied {len(file_paths)} files to temp folder")
        except Exception as e:
            self.set_status(f"Error: {e}")

    def _clear_results(self) -> None:
        """Clear search results."""
        self.search_results = []
        self.results_listbox.delete(0, tk.END)
        self.search_var.set("")
        self.open_temp_btn.config(state=tk.DISABLED)
        self.set_status("Results cleared")

    def set_status(self, message: str) -> None:
        """Update status bar message."""
        self.status_var.set(message)

    def set_callbacks(
        self,
        on_index: Callable[[Path], int],
        on_search: Callable[[str], List[SearchResult]],
        on_open_results: Callable[[List[Path]], None],
        on_count_files: Callable[[Path], int] = None
    ) -> None:
        """
        Set callback functions for app actions.

        Args:
            on_index: Called when indexing is requested
            on_search: Called when search is performed
            on_open_results: Called when opening results in temp
            on_count_files: Called to count files in a folder
        """
        self.on_index = on_index
        self.on_search = on_search
        self.on_open_results = on_open_results
        self.on_count_files = on_count_files

    def _create_tix_panel(self, parent: ttk.Frame) -> None:
        """Create the TIX assistant chat panel."""
        # TIX container with border effect
        tix_outer = tk.Frame(
            parent,
            bg=self.colors['border'],
            padx=1,
            pady=1
        )
        tix_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))

        tix_frame = tk.Frame(
            tix_outer,
            bg=self.colors['card'],
            width=280
        )
        tix_frame.pack(fill=tk.BOTH, expand=True)
        tix_frame.pack_propagate(False)

        # TIX Header
        header_frame = tk.Frame(tix_frame, bg=self.colors['accent'])
        header_frame.pack(fill=tk.X)

        header_label = tk.Label(
            header_frame,
            text="TIX - Your Guide",
            font=('Helvetica', 11, 'bold'),
            bg=self.colors['accent'],
            fg='white',
            pady=8
        )
        header_label.pack()

        # Chat display area
        chat_frame = tk.Frame(tix_frame, bg=self.colors['card'])
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Scrollable chat
        chat_scroll = ttk.Scrollbar(chat_frame)
        chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.tix_chat = tk.Text(
            chat_frame,
            font=('Helvetica', 10),
            bg=self.colors['card'],
            fg=self.colors['text'],
            wrap=tk.WORD,
            state=tk.DISABLED,
            borderwidth=0,
            highlightthickness=0,
            yscrollcommand=chat_scroll.set,
            padx=5,
            pady=5
        )
        self.tix_chat.pack(fill=tk.BOTH, expand=True)
        chat_scroll.config(command=self.tix_chat.yview)

        # Configure text tags for styling
        self.tix_chat.tag_configure(
            'tix',
            foreground=self.colors['accent'],
            font=('Helvetica', 10, 'bold')
        )
        self.tix_chat.tag_configure(
            'user',
            foreground=self.colors['text_secondary'],
            font=('Helvetica', 10, 'italic')
        )

        # Input area
        input_frame = tk.Frame(tix_frame, bg=self.colors['card'])
        input_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.tix_input = tk.Entry(
            input_frame,
            font=('Helvetica', 10),
            bg='#F0F0F0',
            fg=self.colors['text'],
            relief='flat',
            borderwidth=0
        )
        self.tix_input.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 5))
        self.tix_input.insert(0, "Ask TIX a question...")
        self.tix_input.config(fg=self.colors['text_secondary'])

        # Placeholder behavior
        self.tix_input.bind('<FocusIn>', self._tix_input_focus_in)
        self.tix_input.bind('<FocusOut>', self._tix_input_focus_out)
        self.tix_input.bind('<Return>', self._tix_send_message)

        # Send button
        send_btn = tk.Button(
            input_frame,
            text="Send",
            font=('Helvetica', 9),
            bg=self.colors['accent'],
            fg='white',
            relief='flat',
            padx=10,
            pady=3,
            command=self._tix_send_message
        )
        send_btn.pack(side=tk.RIGHT)

    def _init_tix(self) -> None:
        """Initialize TIX in background and show greeting."""
        self._tix_add_message("TIX", "Loading...", 'tix')

        def load_tix():
            try:
                self.tix.load()
                greeting = self.tix.get_greeting()
                self.root.after(0, lambda: self._tix_show_greeting(greeting))
            except Exception as e:
                self.root.after(0, lambda: self._tix_add_message(
                    "TIX",
                    f"Oops! I had trouble starting up. Error: {e}",
                    'tix'
                ))

        thread = threading.Thread(target=load_tix, daemon=True)
        thread.start()

    def _tix_show_greeting(self, greeting: str) -> None:
        """Show TIX greeting after loading."""
        # Clear the loading message
        self.tix_chat.config(state=tk.NORMAL)
        self.tix_chat.delete(1.0, tk.END)
        self.tix_chat.config(state=tk.DISABLED)
        # Show greeting
        self._tix_add_message("TIX", greeting, 'tix')

    def _tix_add_message(self, sender: str, message: str, tag: str) -> None:
        """Add a message to the TIX chat."""
        self.tix_chat.config(state=tk.NORMAL)

        if self.tix_chat.get(1.0, tk.END).strip():
            self.tix_chat.insert(tk.END, "\n\n")

        self.tix_chat.insert(tk.END, f"{sender}: ", tag)
        self.tix_chat.insert(tk.END, message)
        self.tix_chat.see(tk.END)
        self.tix_chat.config(state=tk.DISABLED)

    def _tix_input_focus_in(self, event) -> None:
        """Handle focus in on TIX input."""
        if self.tix_input.get() == "Ask TIX a question...":
            self.tix_input.delete(0, tk.END)
            self.tix_input.config(fg=self.colors['text'])

    def _tix_input_focus_out(self, event) -> None:
        """Handle focus out on TIX input."""
        if not self.tix_input.get():
            self.tix_input.insert(0, "Ask TIX a question...")
            self.tix_input.config(fg=self.colors['text_secondary'])

    def _tix_send_message(self, event=None) -> None:
        """Send a message to TIX and get response."""
        message = self.tix_input.get().strip()
        if not message or message == "Ask TIX a question...":
            return

        # Show user message
        self._tix_add_message("You", message, 'user')
        self.tix_input.delete(0, tk.END)

        # Get TIX response in background
        def get_response():
            try:
                response = self.tix.respond(message)
                self.root.after(0, lambda: self._tix_add_message("TIX", response, 'tix'))
            except Exception as e:
                self.root.after(0, lambda: self._tix_add_message(
                    "TIX",
                    "Sorry, I had trouble understanding that. Try asking another way!",
                    'tix'
                ))

        thread = threading.Thread(target=get_response, daemon=True)
        thread.start()

    def run(self) -> None:
        """Start the application main loop."""
        self.root.mainloop()
