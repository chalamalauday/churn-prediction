document.getElementById("prediction-form")?.addEventListener("submit", (event) => {
  const form = event.currentTarget;
  if (!form.checkValidity()) {
    event.preventDefault();
  }
});
