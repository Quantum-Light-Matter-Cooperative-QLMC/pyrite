// PyData keeps the mobile contents dialog open over same-page destinations.
// Close it before the browser follows the fragment. The theme restores the
// sidebar and updates the toggle's aria-expanded state on the close event.
document.getElementById("pst-secondary-sidebar-modal")?.addEventListener("click", (event) => {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey ||
      event.shiftKey || event.altKey) {
    return;
  }
  if (event.target.closest('a[href^="#"]')) {
    event.currentTarget.close();
  }
});
