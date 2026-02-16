"""TIX - The Interactive eXplainer assistant powered by TinyBERT."""

import numpy as np
from typing import List, Tuple, Optional
from .query_processor import QueryProcessor


class TixAssistant:
    """
    TIX - A helpful assistant that explains the RAG app to users.

    Uses TinyBERT to match user questions to predefined helpful responses.
    Only discusses app usage - never reveals source code or technical details.
    """

    def __init__(self):
        """Initialize TIX with the QueryProcessor model."""
        self.processor = QueryProcessor()
        self.knowledge_base: List[Tuple[str, str]] = []
        self.knowledge_embeddings: Optional[np.ndarray] = None
        self._setup_knowledge_base()

    def _setup_knowledge_base(self) -> None:
        """Set up TIX's knowledge about the app."""
        # Format: (trigger phrases/questions, response)
        self.knowledge_base = [
            # Greetings
            (
                "hello hi hey greetings start help",
                "Hello! I'm TIX, your guide to this app. I'm here to help you find "
                "documents quickly and easily. Just ask me anything about how to use this tool!"
            ),

            # What is this app
            (
                "what is this app what does this do what is rag purpose of this application explain",
                "This is a Smart Document Finder! Think of it like a super-powered search engine "
                "for your files. Instead of searching by exact words, it understands what you're "
                "looking for and finds documents with similar meaning. Upload a folder of files, "
                "and I'll help you find exactly what you need!"
            ),

            # How to get started
            (
                "how do i start begin first step getting started how to use",
                "Getting started is easy! Here's what to do:\n\n"
                "1. Click 'Browse...' to select a folder containing your documents\n"
                "2. Click 'Index' to let me learn about your files (this only takes a moment)\n"
                "3. Type what you're looking for in the search box\n"
                "4. Press Enter or click 'Search'\n\n"
                "That's it! I'll show you the most relevant files."
            ),

            # What is indexing
            (
                "what is index indexing why index what does index do scanning",
                "Indexing is like me reading through all your documents so I can remember what's "
                "in them. When you click 'Index', I look at each file and create a mental map of "
                "the content. This way, when you search, I already know where to find things! "
                "You only need to index once per folder."
            ),

            # How to search
            (
                "how to search searching find documents query looking for",
                "Just type what you're looking for in plain English! For example:\n\n"
                "- 'quarterly sales report'\n"
                "- 'instructions for setting up the printer'\n"
                "- 'meeting notes from last month'\n\n"
                "I understand meaning, not just exact words. So 'car maintenance' would also "
                "find documents about 'vehicle repair' or 'auto service'!"
            ),

            # What files are supported
            (
                "what files supported file types documents format can read",
                "I can read many types of files:\n\n"
                "- Text files (.txt)\n"
                "- Documents (.md)\n"
                "- PDFs (.pdf)\n"
                "- Code files (.py, .js)\n"
                "- Data files (.json, .csv)\n\n"
                "Just put them in a folder and I'll handle the rest!"
            ),

            # Results explanation
            (
                "results what do results mean percentage match score",
                "When you search, I show you files ranked by how well they match your query. "
                "The percentage shows how confident I am - higher means a better match!\n\n"
                "- 80%+ : Excellent match, very relevant\n"
                "- 60-80% : Good match, likely helpful\n"
                "- Below 60% : Might be related\n\n"
                "Double-click any result to preview its content!"
            ),

            # Temp folder
            (
                "temp folder temporary open results copy files where are files",
                "When you click 'Open Results in Temp Folder', I copy the matching files to a "
                "special folder on your computer and open it for you. This lets you easily "
                "access, copy, or share the files you found without hunting through your "
                "original folders. The temp folder is cleaned up automatically."
            ),

            # No results
            (
                "no results nothing found empty can't find not finding",
                "If you're not finding what you need, try:\n\n"
                "- Using different words (try synonyms)\n"
                "- Being more general or more specific\n"
                "- Making sure you've indexed the right folder\n"
                "- Checking if the file type is supported\n\n"
                "Remember, I search by meaning, so describe what you're looking for!"
            ),

            # Folder size / too many files
            (
                "too many files folder size limit large big slow killed crashed memory",
                "For best performance, I recommend folders with fewer than 1,000 files. "
                "I can handle up to 5,000 files, but more than that may cause memory issues.\n\n"
                "Tips for large collections:\n"
                "- Organize files into specific project folders\n"
                "- Index one project folder at a time\n"
                "- Avoid selecting your entire home directory!\n\n"
                "Smaller, focused folders give better and faster results."
            ),

            # Browse folder
            (
                "browse folder select directory choose location database",
                "The 'Browse...' button lets you pick which folder contains your documents. "
                "Navigate to the folder you want to search through and select it. This folder "
                "becomes your 'database' - all the files inside (including subfolders) will "
                "be searchable after you click 'Index'."
            ),

            # Clear results
            (
                "clear reset start over new search",
                "Click 'Clear Results' to empty the results list and start fresh. Your indexed "
                "documents stay in memory, so you can immediately search for something new. "
                "If you want to search a different folder, just click 'Browse...' and select "
                "a new location."
            ),

            # Privacy/Security
            (
                "privacy secure safe data where stored security",
                "Your documents stay on your computer - I never send them anywhere! "
                "Everything happens locally on your machine. The only things I create are "
                "temporary copies when you open results, and those are stored in a folder "
                "you can access anytime."
            ),

            # About TIX
            (
                "who are you what are you tix about yourself",
                "I'm TIX - The Interactive eXplainer! I'm your friendly guide to this app. "
                "My job is to help you understand how to use this tool and answer your questions. "
                "I'm always here in this little chat box, ready to help whenever you need me!"
            ),

            # Thanks/Goodbye
            (
                "thanks thank you goodbye bye great helpful",
                "You're welcome! I'm always here if you need help. Happy searching!"
            ),

            # Fallback for code/technical questions
            (
                "code source how built programming technical implementation api",
                "I'm here to help you use the app, not discuss how it's built! "
                "If you have questions about finding documents or using features, "
                "I'd be happy to help with that instead."
            ),
        ]

    def load(self) -> None:
        """Load the model and pre-compute knowledge embeddings."""
        self.processor.load()

        # Pre-compute embeddings for all knowledge base triggers
        triggers = [item[0] for item in self.knowledge_base]
        embeddings = []
        for trigger in triggers:
            emb = self.processor.encode(trigger)
            embeddings.append(emb)

        self.knowledge_embeddings = np.array(embeddings)

    def get_greeting(self) -> str:
        """Get the initial greeting message."""
        return (
            "Hi! I'm TIX, your friendly guide!\n\n"
            "Welcome to the Smart Document Finder. This app helps you search through "
            "your files using everyday language - just describe what you're looking for, "
            "and I'll find the most relevant documents.\n\n"
            "To get started:\n"
            "1. Click 'Browse...' to select your folder\n"
            "2. Click 'Index' to scan your files\n"
            "3. Type your search and press Enter\n\n"
            "I'll be right here if you have any questions!"
        )

    def respond(self, user_message: str) -> str:
        """
        Generate a response to a user message.

        Args:
            user_message: The user's question or message

        Returns:
            TIX's helpful response
        """
        if not self.processor.is_loaded:
            self.load()

        # Encode the user's message
        user_embedding = self.processor.encode(user_message.lower())

        # Find the most similar knowledge base entry
        similarities = np.dot(self.knowledge_embeddings, user_embedding)
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]

        # If confidence is too low, give a generic helpful response
        if best_score < 0.3:
            return (
                "I'm not quite sure what you're asking, but I'm here to help you use "
                "this app! You can ask me things like:\n\n"
                "- How do I get started?\n"
                "- What files can you search?\n"
                "- What do the results mean?\n"
                "- How does searching work?\n\n"
                "What would you like to know?"
            )

        return self.knowledge_base[best_idx][1]

    @property
    def is_loaded(self) -> bool:
        """Check if TIX is ready."""
        return self.processor.is_loaded
