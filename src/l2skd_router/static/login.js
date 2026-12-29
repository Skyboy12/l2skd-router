"use strict";

(function () {
  const form = document.getElementById("login-form");
  const errBox = document.getElementById("login-error");
  const submitBtn = document.getElementById("login-submit");

  function showError(msg) {
    errBox.textContent = msg;
    errBox.classList.remove("hidden");
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errBox.classList.add("hidden");
    submitBtn.disabled = true;
    submitBtn.textContent = "Signing in...";

    const username = document.getElementById("username").value.trim() || "admin";
    const password = document.getElementById("password").value;
    const remember = document.getElementById("remember").checked;

    try {
      const resp = await fetch("/admin/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password, remember }),
        credentials: "same-origin",
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        showError(data.error || "Sign in failed. Check credentials and try again.");
        return;
      }
      window.location.href = "/admin";
    } catch (_err) {
      showError("Network error contacting router. Please try again.");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Sign In";
    }
  });
})();
