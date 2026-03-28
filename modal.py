import streamlit as st
import sqlite3
import bcrypt

DB_NAME = "users.db"

# -------------------------------
# DB SETUP
# -------------------------------
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password BLOB NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# -------------------------------
# HELPERS
# -------------------------------
def create_user(username, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())

    try:
        c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed))
        conn.commit()
        return True, "User created successfully"
    except sqlite3.IntegrityError:
        return False, "Username already exists"
    finally:
        conn.close()


def authenticate_user(username, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("SELECT password FROM users WHERE username = ?", (username,))
    result = c.fetchone()
    conn.close()

    if result:
        stored_hash = result[0]
        if bcrypt.checkpw(password.encode(), stored_hash):
            return True
    return False


# -------------------------------
# SESSION STATE
# -------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = None


# -------------------------------
# AUTH MODAL
# -------------------------------
@st.dialog("Login / Sign Up")
def auth_modal():
    tab1, tab2 = st.tabs(["Login", "Sign Up"])

    # LOGIN
    with tab1:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")

        if st.button("Login"):
            if authenticate_user(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid credentials")

    # SIGNUP
    with tab2:
        new_user = st.text_input("New Username", key="signup_user")
        new_pass = st.text_input("New Password", type="password", key="signup_pass")

        if st.button("Sign Up"):
            if len(new_user) < 3 or len(new_pass) < 5:
                st.warning("Username >=3 chars, Password >=5 chars")
            else:
                success, msg = create_user(new_user, new_pass)
                if success:
                    st.success(msg)
                else:
                    st.error(msg)


# # -------------------------------
# # MAIN UI
# # -------------------------------
# st.title("🔐 Streamlit Auth System")

# if st.session_state.logged_in:
#     st.success(f"Welcome, {st.session_state.username}!")

#     if st.button("Logout"):
#         st.session_state.logged_in = False
#         st.session_state.username = None
#         st.rerun()

#     # Your protected content here
#     st.write("🚀 This is protected content")

# else:
#     st.warning("You are not logged in")

#     if st.button("Login / Sign Up"):
#         auth_modal()