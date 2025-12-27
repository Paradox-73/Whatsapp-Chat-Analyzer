# WhatsApp Chat Insider 🕵️

A sophisticated, private-by-design analytics tool to visualize and understand the dynamics of your WhatsApp group chats. This application runs entirely on your local machine.

## Is This Application Safe and Private?
This is a critical question, and the answer depends on how you use the tool.

### 1. Local-Only Analysis (100% Private)
If you only use the main `streamlit run chat.py` dashboard and upload your file there, **your chat data never leaves your computer**. All parsing and analysis happen locally. In this mode, the tool is completely private. The only trade-off is that the "Topic" classification will be based on a simple keyword search, which is less accurate than the AI-powered alternative.

### 2. Optional AI-Powered Analysis (Privacy Considerations)
To unlock the full potential of the dashboard, you can run the optional `phrase.py` and `lexi.py` scripts.

*   **What Happens?** These scripts send the text content of your chat messages to Google's servers to be analyzed by their Gemini AI model. The connection is secure and encrypted.
*   **What is Google's Data Policy?** The key privacy concern is what Google does with that data. According to the official **[Gemini API FAQ](https://ai.google.dev/faq)**:
    > **"Google does not use customer data (like the text you send) from the Gemini API to train our models."**
*   **What This Means:** While your data is sent to Google for processing, their stated policy is that it is **not** stored or used to train their public AI models. This is a standard and crucial privacy protection for enterprise-grade AI services.
*   **Conclusion:** Using the AI features is **entirely optional**. If you are comfortable with Google's API data policy, they provide a much deeper and more accurate analysis. If you are not, you can still use the dashboard in its 100% private, local-only mode.

## Compatibility
This tool is designed to work with the standard English WhatsApp chat export format (`DD/MM/YY, HH:MM - Sender: Message`). If your phone's language or region settings result in a different format, the script may fail to parse the file.

If you encounter errors, the regular expression in `chat.py` and `phrase.py` (defined as `date_regex = r'...'`) may need to be adjusted to match your specific format.

## Dashboard Features Explored
Here is a detailed guide to the insights you can uncover with the dashboard.

---
### Tab 1: 📈 Activity
A high-level overview of the chat's pulse.

*   **Metric Cards:**
    *   **Messages:** Total messages sent.
    *   **Msgs/Active Day:** Average messages on days the group was actually talking.
    *   **Peak Day:** The most talkative day of the week.
    *   **Avg Length:** Average characters per message.
*   **Visualizations:**
    *   **Activity Timeline:** A line chart showing message volume over time. Perfect for spotting major events or periods of inactivity.
    *   **Hourly Habits:** A bar chart showing the busiest hours of the day. See if your group are night owls or early birds.

---
### Tab 2: 🧠 Psycho-Metrics
Uncover the hidden behavioral dynamics of the group. *(Only available in "Overview" mode).*

*   **Attachment & Dominance Table:**
    *   **Reply Time:** The average time (in minutes) a person takes to reply to someone. Low numbers suggest eagerness.
    *   **Ignored Count:** How many times a person "double-texted" after being ignored for 15+ minutes.
    *   **Avg Streak:** The average number of consecutive messages a person sends before someone else speaks. A high number can indicate conversational dominance.
*   **Influence Scores (Rant & Fun Contagion):**
    *   This unique score measures a person's ability to influence the group's mood. A high **Rant Contagion** means that when this person complains, others tend to join in. A high **Fun Contagion** means that when they tell a joke, they get the group laughing with them.

---
### Tab 3: 🗣️ Topics
Breaks down *what* the group talks about.

*   **Topic Breakdown:** A pie chart showing the percentage of conversations dedicated to categories like "Study," "Fun," "Rant," etc.
*   **Top Vocabulary:** The most frequently used meaningful words, revealing the group's unique slang and lexicon.
*   **Most Repeated Phrases:** Finds the group's inside jokes, memes, and common sayings by identifying frequently repeated multi-word phrases.
*   **Most Tagged Members:** A leaderboard of who gets `@mentioned` the most.

---
### Tab 4: 💬 Convo Health
Analyzes the structure of conversations. A "conversation" is a series of messages where the gap between each is less than 15 minutes. *(Only available in "Overview" mode).*

*   **Conversation Scatter Plot:** A powerful visualization where each dot is a conversation. It helps you see if longer conversations are also "deeper" (have more messages) or if they are just slow back-and-forths.
*   **Weekly Trends:** Tracks if conversations are getting longer or shorter over time.

---
### Tab 5: 🤝 Network
Visualizes the social web of who talks to whom.

*   **Overview Mode (Network Graph):** Draws a web of all members. A line connects two people if they reply to each other frequently, revealing the "connectors" and potential sub-groups.
*   **Individual Mode (Bar Chart):** When you select one person, this tab shows who they reply to the most, highlighting their main conversational partners.

---
### Tab 6: 📄 Data
A simple table of the processed data (Date, Sender, Message, Category, Sentiment) for you to inspect, search, or sort.

## Getting Started
Follow these steps to set up and run the analysis on your own chat data.

### 1. Prerequisites
-   **Python:** Make sure you have Python installed. You can download it from [python.org](https://python.org).
-   **WhatsApp Chat Export:** Export your target chat from WhatsApp **"Without media"** and save the `.txt` file in this project's directory.

### 2. Installation
1.  **Set up Virtual Environment:**
    ```bash
    python -m venv chat
    .\chat\Scripts\activate
    ```
2.  **Install Dependencies:**
    ```bash
    pip install -r req.txt
    ```

### 3. (Optional) Advanced AI Classification
This step enables the advanced AI-powered features.

1.  **Get a Google AI API Key:**
    -   Visit the [Google AI Studio](https://aistudio.google.com/app/apikey) to create and copy your free API key.

2.  **Create Environment File:**
    -   Open the `.env` file in this directory.
    -   Replace `YOUR_API_KEY_HERE` with your actual key. The line should look like: `GOOGLE_API_KEY="AIza..."`

3.  **Run the AI Helper Scripts:**
    -   Run the scripts from your terminal, passing the path to your chat file as an argument.
    -   First, run `phrase.py` to classify all messages by topic.
        ```bash
        # Replace with your actual file name
        python phrase.py "WhatsApp Chat with Titians.txt"
        ```
    -   Next, run `lexi.py` to build a custom sentiment lexicon.
        ```bash
        # Replace with your actual file name
        python lexi.py "WhatsApp Chat with Titians.txt"
        ```
    These scripts create `_classes.json` and `_lexicon.json` files that the main app will automatically use.

### 4. Running the Application
Once the setup is complete, launch the Streamlit dashboard.

```bash
streamlit run chat.py
```

Your web browser will open with the interactive dashboard. Upload your chat file to begin the analysis.