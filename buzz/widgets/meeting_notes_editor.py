"""Edit a copy. Evidence stays attached to unchanged claims only."""
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from buzz.meeting.meeting_summary import (
    meeting_summary_from_dict,
    meeting_summary_to_dict,
)


class NotesEditor(QDialog):
    fields = {
        "participants": ("name",),
        "topics": ("title", "summary"),
        "decisions": ("text",),
        "action_items": ("task", "owner", "due_date"),
        "open_questions": ("text",),
        "risks": ("text",),
    }

    def __init__(self, artifact, save, parent):
        super().__init__(parent)
        self.resize(750, 520)
        self.setWindowTitle("Edit minutes · Save as new version")
        self.original = meeting_summary_to_dict(artifact.summary)
        self.save = save
        layout = QFormLayout(self)
        self.title = QLineEdit(artifact.summary.title or "")
        self.summary = QPlainTextEdit()
        self.summary.setPlainText(artifact.summary.summary)
        layout.addRow("Title", self.title)
        layout.addRow("Summary", self.summary)
        self.tabs = QTabWidget()
        layout.addRow(self.tabs)
        self.tables = {}
        for key, fields in self.fields.items():
            page = QWidget()
            self.tabs.addTab(page, key.replace("_", " ").title())
            column = QVBoxLayout(page)
            table = QTableWidget(0, len(fields))
            self.tables[key] = table
            table.setHorizontalHeaderLabels(
                [f.replace("_", " ").title() for f in fields]
            )
            table.horizontalHeader().setStretchLastSection(True)
            table.setColumnWidth(0, 330)
            column.addWidget(table)
            for row, data in enumerate(self.original[key]):
                table.insertRow(row)
                for index, field in enumerate(fields):
                    item = QTableWidgetItem(data[field] or "")
                    item.setData(256, row)
                    table.setItem(row, index, item)
            buttons = QHBoxLayout()
            column.addLayout(buttons)
            add = QPushButton("Add row")
            remove = QPushButton("Remove current row")
            add.clicked.connect(lambda _, t=table: t.insertRow(t.rowCount()))
            remove.clicked.connect(lambda _, t=table: t.removeRow(t.currentRow()))
            buttons.addWidget(add)
            buttons.addWidget(remove)
        self.message = QLabel(
            "Due date YYYY-MM-DD or blank. Changed rows lose their original citations."
        )
        self.message.setWordWrap(True)
        layout.addRow(self.message)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.commit)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def commit(self):
        data = dict(
            self.original,
            title=self.title.text().strip() or None,
            summary=self.summary.toPlainText(),
        )
        for key, fields in self.fields.items():
            table = self.tables[key]
            data[key] = []
            for row in range(table.rowCount()):
                first = table.item(row, 0)
                origin = first.data(256) if first else None
                old = self.original[key][origin] if origin is not None else {}
                values = {}
                for index, field in enumerate(fields):
                    cell = table.item(row, index)
                    values[field] = (cell.text() or None) if cell else None
                if old and all(old[f] == values[f] for f in fields):
                    values = old
                elif key == "participants":
                    values["reviewed_speaker_id"] = None
                else:
                    values.update(source_start_ns=None, source_end_ns=None)
                data[key].append(values)
        try:
            result = meeting_summary_from_dict(data)
        except Exception:
            self.message.setText(
                "Check required text, empty rows and dates (YYYY-MM-DD)."
            )
            return
        try:
            self.save(result)
        except Exception:
            self.message.setText(
                "Save failed. Check source changes and storage. Your edits remain here."
            )
            return
        self.accept()
