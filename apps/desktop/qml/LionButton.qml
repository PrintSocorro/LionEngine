import QtQuick
import QtQuick.Controls

Button {
    id: control

    property bool primary: false
    property bool danger: false

    Theme { id: theme }

    implicitHeight: 40
    padding: 14
    leftPadding: 16
    rightPadding: 16
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus

    Accessible.name: text

    contentItem: Text {
        text: control.text
        color: !control.enabled
               ? theme.textMuted
               : control.primary
                 ? theme.background
                 : control.danger
                   ? theme.danger
                   : theme.text
        font.family: theme.fontFamily
        font.pixelSize: 13
        font.weight: Font.DemiBold
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }

    background: Rectangle {
        radius: theme.radiusSmall
        color: !control.enabled
               ? theme.surfaceRaised
               : control.primary
                 ? (control.down ? theme.goldHover : control.hovered ? theme.goldHover : theme.gold)
                 : control.danger
                   ? theme.dangerSoft
                   : control.down
                     ? theme.surfaceHover
                     : control.hovered
                       ? theme.surfaceHover
                       : theme.surfaceRaised
        border.width: control.visualFocus ? 2 : 1
        border.color: control.visualFocus
                      ? theme.gold
                      : control.danger
                        ? theme.danger
                        : theme.border
    }
}
